// A read-only replay command for an isolated PX4 SITL instance.
#include <px4_platform_common/px4_config.h>
#include <cstdio>
#include <cmath>
#include "neuroflight_actor.hpp"

extern "C" __EXPORT int neuroflight_main(int argc, char **argv);

extern "C" int neuroflight_main(int argc, char **argv)
{
    if (argc != 3) { return 1; }
    FILE *inputs = fopen(argv[1], "rb");
    FILE *targets = fopen(argv[2], "rb");
    if (!inputs || !targets) {
        if (inputs) { fclose(inputs); }
        if (targets) { fclose(targets); }
        return 1;
    }
    float obs[neuroflight::input_size], actions[4], expected[4];
    float max_error = 0.0f;
    unsigned samples = 0;
    bool ok = true;
    while (ok) {
        const auto count = fread(obs, 1, sizeof(obs), inputs);
        if (!count) { break; }
        if (count != sizeof(obs) || fread(expected, 1, sizeof(expected), targets) != sizeof(expected)
            || !neuroflight::predict(obs, actions)) {
            ok = false;
            break;
        }
        for (unsigned i = 0; i < 4; i++) {
            const float error = fabsf(actions[i] - expected[i]);
            if (!std::isfinite(error)) { ok = false; break; }
            if (error > max_error) { max_error = error; }
        }
        samples++;
    }
    ok = ok && samples >= 1000 && feof(inputs) && fgetc(targets) == EOF
        && !ferror(targets) && !ferror(inputs);
    fclose(inputs);
    fclose(targets);
    if (!ok) { return 1; }
    printf("NF_REPLAY samples=%u max_error=%.10g\n", samples, static_cast<double>(max_error));
    return max_error <= 1e-5f ? 0 : 1;
}
