//! A small Linux shell. The desktop API is authenticated, loopback only, and
//! uses a dedicated backend session for editor, terminal and training operations.
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};
use tauri::{
    webview::{DownloadEvent, NewWindowResponse},
    Manager, WebviewUrl, WebviewWindowBuilder, WindowEvent,
};

type Backend = Arc<Mutex<Option<Child>>>;

fn config() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap()).join(".config"))
        .join("neuroflight")
}
fn json_file(name: &str) -> Value {
    fs::read(config().join(name))
        .ok()
        .and_then(|data| serde_json::from_slice(&data).ok())
        .unwrap_or(Value::Null)
}

fn stop(child: &Backend) {
    if let Some(mut worker) = child.lock().unwrap().take() {
        drop(worker.stdin.take());
        for _ in 0..100 {
            if matches!(worker.try_wait(), Ok(Some(_))) {
                return;
            }
            thread::sleep(Duration::from_millis(80));
        }
        let _ = worker.kill();
        let _ = worker.wait();
    }
}

fn error_dialog(message: &str) -> bool {
    Command::new("zenity")
        .args([
            "--question",
            "--no-markup",
            "--title=NeuroFlight",
            "--ok-label=重试",
            "--cancel-label=退出",
            "--text",
            message,
        ])
        .status()
        .is_ok_and(|s| s.success())
}

fn spawn(child: &Backend) -> Result<(String, String), String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let base = exe.parent().unwrap();
    let startup = config().join("startup.log");
    fs::create_dir_all(config()).map_err(|e| e.to_string())?;
    let log = File::create(&startup).map_err(|e| e.to_string())?;
    let mut proc = Command::new(base.join("python/bin/python3.11"))
        .args(["-I", "-B", "-m", "neuroflight.desktop"])
        .arg(base.join("frontend"))
        .current_dir(base)
        .env_remove("PYTHONPATH")
        .env_remove("PYTHONHOME")
        .env("PYTHONNOUSERSITE", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(log)
        .spawn()
        .map_err(|e| e.to_string())?;
    let output = proc.stdout.take().unwrap();
    *child.lock().unwrap() = Some(proc);
    let (tx, rx) = std::sync::mpsc::channel();
    thread::spawn(move || {
        let mut raw = String::new();
        let _ = BufReader::new(output).read_line(&mut raw);
        let _ = tx.send(raw);
    });
    let raw = rx
        .recv_timeout(Duration::from_secs(45))
        .map_err(|_| "后台启动超时")?;
    let reply: Value = serde_json::from_str(&raw)
        .map_err(|_| format!("后台启动失败，请查看 {}", startup.display()))?;
    if let Some(msg) = reply["error"].as_str() {
        return Err(msg.into());
    }
    if reply["version"] != env!("CARGO_PKG_VERSION") {
        return Err("界面和后台版本不一致，请重新安装。".into());
    }
    let origin = reply["origin"].as_str().ok_or("服务地址无效")?;
    if !origin
        .strip_prefix("http://127.0.0.1:")
        .is_some_and(|s| s.parse::<u16>().is_ok())
    {
        return Err("服务地址无效".into());
    }
    let token = reply["token"]
        .as_str()
        .filter(|s| s.len() > 32)
        .ok_or("会话未就绪")?;
    Ok((origin.to_owned(), token.to_owned()))
}

fn show(app: &tauri::AppHandle, origin: String, token: String) -> tauri::Result<()> {
    let script = format!(
        "if(location.origin==={}) Object.defineProperty(window,'__NF_TOKEN__',{{value:{}}});",
        json!(origin),
        json!(token)
    );
    let address = origin.parse::<tauri::Url>().unwrap();
    let window = if json_file("preferences.json")["rememberWindow"] != false {
        json_file("window.json")
    } else {
        Value::Null
    };
    let (max_w, max_h) = app
        .primary_monitor()
        .ok()
        .flatten()
        .map(|monitor| {
            let area = monitor
                .work_area()
                .size
                .to_logical::<f64>(monitor.scale_factor());
            (area.width.max(820.), area.height.max(540.))
        })
        .unwrap_or((3840., 2160.));
    let w = window["w"].as_f64().unwrap_or(1320.).clamp(820., max_w);
    let h = window["h"].as_f64().unwrap_or(840.).clamp(540., max_h);
    let main = WebviewWindowBuilder::new(app, "main", WebviewUrl::External(address))
        .title("NeuroFlight")
        .inner_size(w, h)
        .min_inner_size(820., 540.)
        .maximized(window["maximized"] == true)
        .initialization_script(script)
        .on_navigation(move |url| url.origin().ascii_serialization() == origin)
        .on_new_window(|_, _| NewWindowResponse::Deny)
        .on_download(|_, event| {
            if let DownloadEvent::Requested { destination, .. } = event {
                let suggested = destination
                    .file_name()
                    .and_then(|s| s.to_str())
                    .filter(|s| !s.starts_with('.') && !s.contains(['/', '\\', '\n']))
                    .unwrap_or("NeuroFlight");
                let Ok(out) = Command::new("zenity")
                    .args([
                        "--file-selection",
                        "--save",
                        "--confirm-overwrite",
                        "--title=NeuroFlight · 导出文件",
                        &format!("--filename={suggested}"),
                    ])
                    .output()
                else {
                    return false;
                };
                if !out.status.success() {
                    return false;
                }
                *destination = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
                return destination.is_absolute();
            }
            true
        })
        .build()?;
    let view = main.clone();
    main.on_window_event(move |ev| {
        if let WindowEvent::CloseRequested { api, .. } = ev {
            // On GTK, the window size can include decorations. Restore the actual
            // webview viewport, or the window grows on every close and reopen.
            let remember = json_file("preferences.json")["rememberWindow"] != false;
            let maximized = view.is_maximized().unwrap_or(false);
            let v = view.clone();
            let script = r#"(!window.neuroFlightDirty?.() ||
              confirm(document.documentElement.lang.startsWith('en')
                ? 'Discard unsaved changes and quit?' : '有未保存的修改，确定退出吗？'))
                ? [window.innerWidth, window.innerHeight] : false"#;
            if view
                .eval_with_callback(script, move |raw| {
                    if raw == "false" {
                        return;
                    }
                    if remember {
                        if let Ok([width, height]) = serde_json::from_str::<[u32; 2]>(&raw) {
                            let mut state = if maximized {
                                json_file("window.json")
                            } else {
                                Value::Null
                            };
                            if !state.is_object() {
                                state = json!({"w":width,"h":height});
                            }
                            state["maximized"] = json!(maximized);
                            let _ = fs::write(config().join("window.json"), state.to_string());
                        }
                    }
                    let _ = v.destroy();
                })
                .is_ok()
            {
                api.prevent_close();
            }
        }
    });
    if let Some(splash) = app.get_webview_window("loading") {
        splash.destroy()?
    }
    if std::env::args().any(|arg| arg == "--self-test") {
        let test = main.clone();
        let handle = app.clone();
        thread::spawn(move || {
            for _ in 0..40 {
                thread::sleep(Duration::from_millis(500));
                let (tx, rx) = std::sync::mpsc::channel();
                let _ = test.eval_with_callback(
                    r#"JSON.stringify({
                    page: !!document.querySelector('.workspace-side'),
                    width:window.innerWidth, height:window.innerHeight,
                    sidebarHeight:Math.round(document.querySelector('.workspace-side')?.getBoundingClientRect().height||0),
                    sidebarMode:document.querySelector('.workspace-side')?.parentElement && getComputedStyle(document.querySelector('.workspace-side').parentElement).display,
                    zoom:document.querySelector('.zoom-bar button:nth-child(2)')?.textContent,
                    language:document.documentElement.lang,
                    greeting:!!document.querySelector('dialog.welcome[open]'),
                    entering:!!document.querySelector('dialog.welcome[open][data-auto-enter="true"]'),
                    visible:!!document.querySelector('.workspace-content') &&
                      getComputedStyle(document.querySelector('.workspace-content')).visibility === 'visible',
                    sky:[...document.querySelectorAll('canvas.particle-sky')].map(c => {
                      const r = c.getBoundingClientRect()
                      return [Math.round(r.width), Math.round(r.height),getComputedStyle(c).pointerEvents]
                    }),
                    settings: !!document.querySelector('.settings-link'),
                    server: !!document.querySelector('.workspace-indicator[data-active="true"]'),
                    webgl: !!document.createElement('canvas').getContext('webgl2')
                })"#,
                    move |data| {
                        let _ = tx.send(data);
                    },
                );
                if let Ok(raw) = rx.recv_timeout(Duration::from_secs(1)) {
                    let status = serde_json::from_str::<String>(&raw).unwrap_or(raw);
                    if let Ok(report) = serde_json::from_str::<Value>(&status) {
                        // A first launch can legitimately wait for a name. A timed greeting must finish.
                        if report["server"] == true
                            && report["settings"] == true
                            && report["entering"] == false
                            && (report["greeting"] == true || report["visible"] == true)
                        {
                            println!("NeuroFlight self-test {report}");
                            let _ = test.close();
                            return;
                        }
                    }
                }
            }
            eprintln!("工作台自检超时");
            handle.exit(2);
        });
    }
    Ok(())
}

fn main() {
    let service: Backend = Arc::default();
    let worker = service.clone();
    let app = tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _, _| {
            if let Some(view) = app
                .get_webview_window("main")
                .or_else(|| app.get_webview_window("loading"))
            {
                let _ = view.unminimize();
                let _ = view.set_focus();
            }
        }))
        .setup(move |app| {
            WebviewWindowBuilder::new(app, "loading", WebviewUrl::App("index.html".into()))
                .title("NeuroFlight")
                .inner_size(470., 240.)
                .resizable(false)
                .center()
                .build()?;
            let handle = app.handle().clone();
            thread::spawn(move || {
                loop {
                    match spawn(&worker) {
                        Ok((origin, token)) => match show(&handle, origin, token) {
                            Ok(()) => break,
                            Err(e) => {
                                eprintln!("{e}");
                                handle.exit(1);
                                return;
                            }
                        },
                        Err(message) => {
                            stop(&worker);
                            if !error_dialog(&message) {
                                handle.exit(1);
                                return;
                            }
                        }
                    }
                }
                loop {
                    let finished = {
                        let mut guard = worker.lock().unwrap();
                        let Some(proc) = guard.as_mut() else { return };
                        matches!(proc.try_wait(), Ok(Some(_)))
                    };
                    if finished {
                        if error_dialog("后台服务意外退出，是否重启工作站？独立训练不受影响。")
                        {
                            handle.request_restart();
                        } else {
                            handle.exit(1)
                        }
                        return;
                    }
                    thread::sleep(Duration::from_millis(500));
                }
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("无法初始化 NeuroFlight");
    app.run(move |_, event| {
        if matches!(event, tauri::RunEvent::Exit) {
            stop(&service)
        }
    });
}
