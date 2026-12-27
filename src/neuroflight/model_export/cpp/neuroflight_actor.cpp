// NeuroFlight deterministic simulation inference. No actuator or device interface.
#include "neuroflight_actor.hpp"
#include "model_parameters.hpp"
#include <cmath>

namespace neuroflight {
namespace {
using namespace parameters;

float clip(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

void heading_frame(const float *o, float *x) {
    const float a=o[3], b=o[4], c=o[5], d=o[6];
    const float yaw=std::atan2(2.f*(d*c+a*b), 1.f-2.f*(b*b+c*c));
    const float cy=std::cos(yaw), sy=std::sin(yaw);
    for (const unsigned i : rotation_offsets) {
        if (i+2 < input_size) {
            x[i] = cy*o[i] + sy*o[i+1];
            x[i+1] = cy*o[i+1] - sy*o[i];
        }
    }
    const float u=std::cos(yaw*.5f), v=std::sin(yaw*.5f);
    x[3] = u*a+v*b;
    x[4] = u*b-v*a;
    x[5] = u*c-v*d;
    x[6] = u*d+v*c;
    if (x[6] < 0.f) for (unsigned i=3; i<=6; ++i) x[i]=-x[i];
}

void dense(const Layer &layer, const float *input, float *output, bool activate) {
    for (unsigned row=0; row<layer.rows; ++row) {
        float sum=0.f;
        const float *w=layer.weights + row*layer.cols;
        for (unsigned col=0; col<layer.cols; ++col) sum+=w[col]*input[col];
        if (layer.bias) sum+=layer.bias[row];
        output[row]=activate ? std::tanh(sum) : sum;
    }
}

void mean(const Layer *layers, const float *x, float *result) {
    // Center the final latent vector for unified models. Legacy precision
    // policies instead subtract the trim action *after* their biased head.
    float a[2][max_width], b[2][max_width];
    const float *state=x, *anchor=trim;
    for (unsigned i=0; i<depth; ++i) {
        dense(layers[i],state,a[i%2],true);
        state=a[i%2];
        if (centered) {
            dense(layers[i],anchor,b[i%2],true);
            anchor=b[i%2];
        }
    }
    const auto &head=layers[depth];
    if (unified) {
        for (unsigned i=0; i<head.cols; ++i) a[(depth-1)%2][i]-=anchor[i];
    }
    dense(head,state,result,false);
    if (centered && !unified) {
        float offset[output_size];
        dense(head,anchor,offset,false);
        for (unsigned i=0;i<output_size;++i) result[i]-=offset[i];
    }
}
} // namespace

bool predict(const float *observation, float *actions) {
    if (!observation || !actions) return false;
    float x[input_size];
    for (unsigned i=0; i<input_size; ++i) {
        if (!std::isfinite(observation[i])) return false;
        x[i]=observation[i];
    }
    float norm=0.f;
    for (unsigned i=3; i<=6; ++i) norm+=x[i]*x[i];
    if (std::fabs(norm-1.f)>1e-4f) return false;
    for (unsigned i=13; i<=16; ++i) if (x[i]<0.f || x[i]>1.00001f) return false;
    if (input_size>=19 && std::fabs(x[17]*x[17]+x[18]*x[18]-1.f)>1e-4f) return false;
    if (centered) heading_frame(observation,x);
    float y[output_size];
    mean(actor,x,y);
    if (blend) {
        float hold[output_size];
        mean(hold_actor,x,hold);
        const float speed=std::sqrt(x[19]*x[19]+x[20]*x[20]+x[21]*x[21]);
        const float u=clip(std::fmax(speed/blend_speed,std::fabs(x[22])/blend_rate),0.f,1.f);
        const float w=u*u*(3.f-2.f*u);
        for (unsigned i=0;i<output_size;++i) y[i]=hold[i]+w*(y[i]-hold[i]);
    }
    for (unsigned i=0; i<output_size; ++i) if (!std::isfinite(y[i])) return false;
    for (unsigned i=0; i<output_size; ++i) actions[i]=clip(y[i],-1.f,1.f);
    return true;
}
} // namespace neuroflight
