FROM ghcr.io/px4/px4-dev-ros2@sha256:46ec0234692faa31897f799426d075d9a5516f3fc8be60c831d954c017b0c5ac

SHELL ["/bin/bash", "-c"]
ENV PX4_MSGS_COMMIT=df266a085bee25557883dd387efcaee2d837f39c
WORKDIR /opt/neuroflight/ros_ws

RUN set -eo pipefail \
    && mkdir -p src/px4_msgs \
    && git -C src/px4_msgs init -q \
    && git -C src/px4_msgs fetch --depth=1 https://github.com/PX4/px4_msgs.git "$PX4_MSGS_COMMIT" \
    && git -C src/px4_msgs checkout --detach FETCH_HEAD \
    && test "$(git -C src/px4_msgs rev-parse HEAD)" = "$PX4_MSGS_COMMIT" \
    && source /opt/ros/jazzy/setup.bash \
    && CMAKE_BUILD_PARALLEL_LEVEL=2 colcon build --merge-install --executor sequential \
        --packages-select px4_msgs --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
    && rm -rf src build log

COPY --chmod=0755 start-smoke /usr/local/bin/neuroflight-sitl-smoke
COPY read_telemetry.py /opt/neuroflight/read_telemetry.py
ENTRYPOINT ["/usr/local/bin/neuroflight-sitl-smoke"]
