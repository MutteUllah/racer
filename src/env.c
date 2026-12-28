/* Mini car-racing environment: track geometry, dynamics, egocentric renderer.
 * Compiled to a shared library and driven from Python via ctypes.
 *
 * Track: closed loop defined in polar coordinates,
 *     r_c(theta) = R0 * (1 + a1 sin(theta+p1) + a2 sin(2 theta+p2) + a3 sin(3 theta+p3))
 * The car's lateral offset from the centerline is approximated radially,
 *     offset = |p| - r_c(atan2(p))
 * which is accurate while the sinusoid amplitudes stay small.
 *
 * Observation: 64x64 RGB egocentric top-down view. The car sits at a fixed
 * pixel and always points up, so a single frame does NOT reveal whether the
 * car is travelling clockwise or counter-clockwise -- that information has to
 * live in the memory model's hidden state.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

#define IMG   64
#define ROWCAR 44        /* car's pixel row: it sees further ahead than behind */
#define COLCAR 32
#define R0    10.0       /* nominal track radius      */
#define TW     1.60      /* track half-width          */
#define SPD    0.35      /* fixed forward speed       */
#define TURN   0.090     /* max heading change / step */
#define PXS    0.109375  /* world units per pixel (7 units across 64 px) */
#define TWO_PI 6.283185307179586

static int g_wavy = 0;   /* 0 = gentle loop, 1 = sign-changing curvature */
void env_set_wavy(int w){ g_wavy = w; }

typedef struct {
    double x, y, th;              /* car pose                       */
    double a1, a2, a3, p1, p2, p3;/* track shape                    */
    double a4, p4;                /* high harmonic (wavy mode)      */
    int    dir;                   /* +1 / -1 travel direction       */
    int    t;
    double prev_a;                /* for the exploratory policy     */
    uint64_t rng;
} Env;

/* ---------------- rng (xorshift64*) ---------------- */
static double rnd(Env *e){
    uint64_t x = e->rng;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    e->rng = x;
    return (double)((x * 2685821657736338717ULL) >> 11) / 9007199254740992.0;
}
static double gauss(Env *e){
    double u1 = rnd(e), u2 = rnd(e);
    if (u1 < 1e-12) u1 = 1e-12;
    return sqrt(-2.0*log(u1)) * cos(TWO_PI*u2);
}

/* ---------------- track ---------------- */
#define KWAVE 6                 /* harmonic that bends the track both ways */
static double r_c(const Env *e, double th){
    return R0 * (1.0 + e->a1*sin(th + e->p1)
                     + e->a2*sin(2.0*th + e->p2)
                     + e->a3*sin(3.0*th + e->p3)
                     + e->a4*sin(KWAVE*th + e->p4));
}
/* signed lateral offset: >0 means outside the centerline */
static double offset_of(const Env *e, double x, double y){
    double th = atan2(y, x);
    return sqrt(x*x + y*y) - r_c(e, th);
}
/* unit tangent of the centerline at angular position th, travelling dir */
static void tangent_of(const Env *e, double th, int dir, double *tx, double *ty){
    double d  = 1e-4;
    double r1 = r_c(e, th - d), r2 = r_c(e, th + d);
    double x1 = r1*cos(th-d), y1 = r1*sin(th-d);
    double x2 = r2*cos(th+d), y2 = r2*sin(th+d);
    double dx = (x2-x1)*dir, dy = (y2-y1)*dir;
    double n  = sqrt(dx*dx + dy*dy) + 1e-12;
    *tx = dx/n; *ty = dy/n;
}

/* ---------------- api ---------------- */
Env*   env_new(void){ Env *e = (Env*)calloc(1, sizeof(Env)); return e; }
void   env_free(Env *e){ free(e); }
int    env_obs_size(void){ return IMG*IMG*3; }
double env_offset(Env *e){ return offset_of(e, e->x, e->y); }
double env_track_width(void){ return TW; }
int    env_direction(Env *e){ return e->dir; }

void env_reset(Env *e, uint64_t seed){
    e->rng = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    for (int i = 0; i < 8; i++) rnd(e);                 /* warm up */
    if (g_wavy){
        /* a_K > 1/(1+K^2) makes the centreline curvature change sign, so the
           loop contains genuine left AND right bends: a single egocentric
           frame then cannot reveal which way round the car is travelling. */
        e->a1 = 0.025*rnd(e); e->a2 = 0.020*rnd(e); e->a3 = 0.015*rnd(e);
        e->a4 = 0.050 + 0.030*rnd(e);
        e->p1 = TWO_PI*rnd(e); e->p2 = TWO_PI*rnd(e); e->p3 = TWO_PI*rnd(e);
        e->p4 = TWO_PI*rnd(e);
    } else {
        /* identical draw order to the original gentle-loop environment */
        e->a1 = 0.070*rnd(e); e->a2 = 0.055*rnd(e); e->a3 = 0.040*rnd(e);
        e->p1 = TWO_PI*rnd(e); e->p2 = TWO_PI*rnd(e); e->p3 = TWO_PI*rnd(e);
        e->a4 = 0.0; e->p4 = 0.0;
    }
    e->dir = (rnd(e) < 0.5) ? 1 : -1;

    double th0 = TWO_PI*rnd(e);
    double off = (rnd(e)*2.0 - 1.0) * 0.45 * TW;        /* start near centre  */
    double r   = r_c(e, th0) + off;
    e->x = r*cos(th0); e->y = r*sin(th0);
    double tx, ty; tangent_of(e, th0, e->dir, &tx, &ty);
    e->th = atan2(ty, tx) + 0.10*gauss(e);
    e->t = 0; e->prev_a = 0.0;
}

/* one step. action in [-1,1] = steering. returns done. */
int env_step(Env *e, double a, double *reward, int max_T){
    if (a >  1.0) a =  1.0;
    if (a < -1.0) a = -1.0;
    e->th += a * TURN;
    e->x  += SPD * cos(e->th);
    e->y  += SPD * sin(e->th);
    e->t  += 1;

    double d = fabs(offset_of(e, e->x, e->y)) / TW;     /* 0 centre, 1 edge */
    int done = 0;
    double r;
    if (d >= 1.0) { r = 0.0; done = 1; }                /* left the track   */
    else          { r = 1.0 - d*d - 0.01*a*a; }
    if (e->t >= max_T) done = 1;
    *reward = r;
    return done;
}

/* egocentric 64x64x3 uint8 render */
void env_render(Env *e, uint8_t *out){
    double ct = cos(e->th), st = sin(e->th);
    for (int i = 0; i < IMG; i++){
        double fwd = (double)(ROWCAR - i) * PXS;
        for (int j = 0; j < IMG; j++){
            double rgt = (double)(j - COLCAR) * PXS;
            double wx = e->x + fwd*ct + rgt*st;
            double wy = e->y + fwd*st - rgt*ct;
            double o  = fabs(offset_of(e, wx, wy));
            uint8_t R, G, B;
            if (o > TW)              { R=60;  G=140; B=60;  }   /* grass      */
            else if (o > 0.88*TW)    { R=235; G=235; B=235; }   /* edge line  */
            else if (o < 0.09*TW)    { R=220; G=200; B=60;  }   /* centreline */
            else                     { R=105; G=105; B=110; }   /* road       */
            int k = (i*IMG + j)*3;
            out[k]=R; out[k+1]=G; out[k+2]=B;
        }
    }
    /* the car itself, always at the same place, always pointing up */
    for (int i = ROWCAR-4; i <= ROWCAR+3; i++)
        for (int j = COLCAR-2; j <= COLCAR+2; j++){
            int k = (i*IMG + j)*3;
            out[k]=210; out[k+1]=40; out[k+2]=40;
        }
}

/* ---------------- exploratory data-collection policy ----------------
 * Temporally-correlated random steering plus a weak bias back toward the
 * centreline. Pure uniform noise drives off the track within ~20 steps and
 * yields almost no useful driving data; the weak bias keeps episodes long
 * enough to be informative while still sweeping the full width of the track.
 */
static double explore_action(Env *e, double noise, double bias){
    double pn = sqrt(e->x*e->x + e->y*e->y) + 1e-12;
    double o  = offset_of(e, e->x, e->y) / TW;          /* signed, normalised */
    /* component of the outward radial direction along the car's left side:
       tells us which way to steer to reduce |offset|, for either travel dir */
    double dotL = (-e->x*sin(e->th) + e->y*cos(e->th)) / pn;
    double tx, ty; tangent_of(e, atan2(e->y, e->x), e->dir, &tx, &ty);
    double dh = atan2(ty, tx) - e->th;
    while (dh >  M_PI) dh -= TWO_PI;
    while (dh < -M_PI) dh += TWO_PI;
    double want = bias * (6.0*dh - 1.6*o*dotL);         /* weak PD driver */
    e->prev_a = 0.80*e->prev_a + noise*gauss(e);        /* correlated noise */
    double a = want + e->prev_a;
    if (a >  1.0) a =  1.0;
    if (a < -1.0) a = -1.0;
    return a;
}

/* Collect n_ep episodes of up to max_T steps.
 * frames: n_ep*max_T*64*64*3 uint8, acts/rews: n_ep*max_T float, lens: n_ep int
 */
void env_collect(uint64_t seed0, int n_ep, int max_T, double noise, double bias,
                 uint8_t *frames, float *acts, float *rews, uint8_t *dones,
                 int32_t *lens, float *offs)
{
    Env *e = env_new();
    const int FS = IMG*IMG*3;
    for (int ep = 0; ep < n_ep; ep++){
        env_reset(e, seed0 + (uint64_t)ep);
        int t = 0;
        for (; t < max_T; t++){
            env_render(e, frames + ((size_t)ep*max_T + t)*FS);
            offs[ep*max_T + t] = (float)(offset_of(e, e->x, e->y)/TW);
            double a = explore_action(e, noise, bias);
            double r; int d = env_step(e, a, &r, max_T);
            acts [ep*max_T + t] = (float)a;
            rews [ep*max_T + t] = (float)r;
            dones[ep*max_T + t] = (uint8_t)d;
            if (d) { t++; break; }
        }
        lens[ep] = t;
    }
    env_free(e);
}
