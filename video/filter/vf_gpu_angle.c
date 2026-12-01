/*
 * This file is part of mpv.
 *
 * mpv is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * mpv is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with mpv.  If not, see <http://www.gnu.org/licenses/>.
 */

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <EGL/eglext_angle.h>
#include <d3d11.h>
#include <dxgi1_2.h>
#include <dwmapi.h>

#include "common/common.h"
#include "options/m_config.h"
#include "osdep/windows_utils.h"
#include "video/filter/vf_gpu.h"
#include "video/out/opengl/angle_dynamic.h"
#include "video/out/opengl/common.h"
#include "video/out/opengl/context.h"
#include "video/out/opengl/context_angle.h"
#include "video/out/opengl/egl_helpers.h"
#include "video/out/opengl/ra_gl.h"
#include "video/out/opengl/utils.h"
#include "video/out/gpu/d3d11_helpers.h"

#if HAVE_D3D_HWACCEL
#include <libavutil/hwcontext.h>
#include "video/d3d.h"
#include "video/mp_image.h"
#endif

struct gl_offscreen_ctx
{
    GL gl;

    ID3D11Device *d3d11_device;
    ID3D11DeviceContext *d3d11_context;

    IDXGIDebug *debug;
    IDXGIInfoQueue *iqueue;

    EGLConfig egl_config;
    EGLDisplay egl_display;
    EGLDeviceEXT egl_device;
    EGLContext egl_context;

#if HAVE_D3D_HWACCEL
    // Hardware output: D3D11 frames on d3d11_device, rendered to through
    // EGL images of their planes.
    AVBufferRef *hw_pool;
    PFNEGLCREATEIMAGEKHRPROC CreateImageKHR;
    PFNEGLDESTROYIMAGEKHRPROC DestroyImageKHR;
    void (EGLAPIENTRY *EGLImageTargetTexture2DOES)(GLenum, void *);
    // The planes of the current frame, released by end_hw_frame.
    int num_hw_planes;
    EGLImageKHR hw_images[MP_MAX_PLANES];
    GLuint hw_textures[MP_MAX_PLANES];
    GLuint hw_fbos[MP_MAX_PLANES];
    struct ra_tex *hw_targets[MP_MAX_PLANES];
#endif
};

static void d3d11_device_destroy(struct offscreen_ctx *ctx)
{
    struct gl_offscreen_ctx *p = ctx->priv;

    PFNEGLRELEASEDEVICEANGLEPROC eglReleaseDeviceANGLE =
        (PFNEGLRELEASEDEVICEANGLEPROC)eglGetProcAddress("eglReleaseDeviceANGLE");

    if (p->egl_display)
        eglTerminate(p->egl_display);
    p->egl_display = EGL_NO_DISPLAY;

    if (p->egl_device && eglReleaseDeviceANGLE)
        eglReleaseDeviceANGLE(p->egl_device);
    p->egl_device = 0;

    SAFE_RELEASE(p->d3d11_context);
    SAFE_RELEASE(p->d3d11_device);

    if (p->debug)
        mp_d3d11_report_live_objects(ctx->log, p->debug, p->iqueue);
    SAFE_RELEASE(p->debug);
    SAFE_RELEASE(p->iqueue);
}

static bool d3d11_device_create(struct offscreen_ctx *ctx, bool debug,
                                const struct angle_opts *opts)
{
    struct gl_offscreen_ctx *p = ctx->priv;

    struct d3d11_device_opts device_opts = {
        .debug = debug,
        .allow_warp = opts->d3d11_warp != 0,
        .force_warp = opts->d3d11_warp == 1,
        .max_feature_level = opts->d3d11_feature_level,
        .min_feature_level = D3D_FEATURE_LEVEL_9_3,
        .max_frame_latency = 3,
        // For hardware output: FFmpeg's D3D11 frames need video support.
        .video_support = true,
    };
    if (!mp_d3d11_create_present_device(ctx->log, &device_opts, &p->d3d11_device))
        return false;
    ID3D11Device_GetImmediateContext(p->d3d11_device, &p->d3d11_context);

    if (ID3D11Device_GetCreationFlags(p->d3d11_device) & D3D11_CREATE_DEVICE_DEBUG)
        mp_d3d11_get_debug_interfaces(ctx->log, &p->debug, &p->iqueue);

    PFNEGLGETPLATFORMDISPLAYEXTPROC eglGetPlatformDisplayEXT =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    if (!eglGetPlatformDisplayEXT)
    {
        MP_FATAL(ctx, "Missing EGL_EXT_platform_base\n");
        return false;
    }
    PFNEGLCREATEDEVICEANGLEPROC eglCreateDeviceANGLE =
        (PFNEGLCREATEDEVICEANGLEPROC)eglGetProcAddress("eglCreateDeviceANGLE");
    if (!eglCreateDeviceANGLE)
    {
        MP_FATAL(ctx, "Missing EGL_EXT_platform_device\n");
        return false;
    }

    p->egl_device = eglCreateDeviceANGLE(EGL_D3D11_DEVICE_ANGLE,
                                         p->d3d11_device, NULL);
    if (!p->egl_device)
    {
        MP_FATAL(ctx, "Couldn't create EGL device\n");
        return false;
    }

    p->egl_display = eglGetPlatformDisplayEXT(EGL_PLATFORM_DEVICE_EXT,
                                              p->egl_device, NULL);
    if (!p->egl_display)
    {
        MP_FATAL(ctx, "Couldn't get EGL display\n");
        return false;
    }

    return true;
}

#if HAVE_D3D_HWACCEL
#ifndef EGL_D3D11_TEXTURE_PLANE_ANGLE
#define EGL_D3D11_TEXTURE_PLANE_ANGLE 0x3492
#endif
#ifndef EGL_D3D11_TEXTURE_ARRAY_SLICE_ANGLE
#define EGL_D3D11_TEXTURE_ARRAY_SLICE_ANGLE 0x3493
#endif
#ifndef EGL_D3D11_TEXTURE_ANGLE
#define EGL_D3D11_TEXTURE_ANGLE 0x3484
#endif

// Submit the rendering into the current hardware frame, and release the
// render targets wrapping its planes. The D3D11 consumer (such as NVENC) uses
// the same device, so its reads are ordered after these writes.
static void gl_end_hw_frame(struct offscreen_ctx *ctx)
{
    struct gl_offscreen_ctx *p = ctx->priv;
    if (!p->num_hw_planes)
        return;
    GL *gl = &p->gl;
    gl->Flush();
    for (int n = 0; n < p->num_hw_planes; n++) {
        ra_tex_free(ctx->ra, &p->hw_targets[n]);
        if (p->hw_fbos[n])
            gl->DeleteFramebuffers(1, &p->hw_fbos[n]);
        if (p->hw_textures[n])
            gl->DeleteTextures(1, &p->hw_textures[n]);
        if (p->hw_images[n])
            p->DestroyImageKHR(p->egl_display, p->hw_images[n]);
        p->hw_fbos[n] = p->hw_textures[n] = 0;
        p->hw_images[n] = EGL_NO_IMAGE_KHR;
    }
    p->num_hw_planes = 0;
}

static bool init_hw_pool(struct gl_offscreen_ctx *p, enum AVPixelFormat sw_format,
                         int w, int h)
{
    if (p->hw_pool) {
        AVHWFramesContext *frames = (void *)p->hw_pool->data;
        if (frames->sw_format == sw_format && frames->width == w &&
            frames->height == h)
            return true;
        av_buffer_unref(&p->hw_pool);
    }
    p->hw_pool = d3d11_create_render_frames(p->d3d11_device, sw_format, w, h);
    return !!p->hw_pool;
}

// Wrap a plane of the D3D11 texture (array slice) as a GL render target.
static struct ra_tex *wrap_plane(struct offscreen_ctx *ctx, ID3D11Texture2D *tex,
                                 int slice, int plane, int w, int h)
{
    struct gl_offscreen_ctx *p = ctx->priv;
    GL *gl = &p->gl;
    int n = p->num_hw_planes++;

    const EGLint attribs[] = {
        EGL_D3D11_TEXTURE_PLANE_ANGLE, plane,
        EGL_D3D11_TEXTURE_ARRAY_SLICE_ANGLE, slice,
        EGL_NONE,
    };
    p->hw_images[n] = p->CreateImageKHR(p->egl_display, EGL_NO_CONTEXT,
                                        EGL_D3D11_TEXTURE_ANGLE,
                                        (EGLClientBuffer)tex, attribs);
    if (p->hw_images[n] == EGL_NO_IMAGE_KHR) {
        MP_VERBOSE(ctx, "Could not create an EGL image of a D3D11 texture "
                   "(0x%x).\n", (unsigned)eglGetError());
        return NULL;
    }

    gl->GenTextures(1, &p->hw_textures[n]);
    gl->BindTexture(GL_TEXTURE_2D, p->hw_textures[n]);
    p->EGLImageTargetTexture2DOES(GL_TEXTURE_2D, p->hw_images[n]);
    gl->BindTexture(GL_TEXTURE_2D, 0);

    gl->GenFramebuffers(1, &p->hw_fbos[n]);
    gl->BindFramebuffer(GL_FRAMEBUFFER, p->hw_fbos[n]);
    gl->FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_TEXTURE_2D, p->hw_textures[n], 0);
    GLenum status = gl->CheckFramebufferStatus(GL_FRAMEBUFFER);
    gl->BindFramebuffer(GL_FRAMEBUFFER, 0);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
        MP_VERBOSE(ctx, "A D3D11 texture plane isn't renderable with OpenGL "
                   "(0x%x).\n", (unsigned)status);
        return NULL;
    }

    p->hw_targets[n] = ra_create_wrapped_fb(ctx->ra, p->hw_fbos[n], w, h);
    return p->hw_targets[n];
}

static struct mp_image *gl_get_hw_frame(struct offscreen_ctx *ctx, int imgfmt,
                                        int w, int h,
                                        struct ra_tex *planes[MP_MAX_PLANES])
{
    struct gl_offscreen_ctx *p = ctx->priv;
    struct mp_image *img = NULL;
    AVFrame *frame = NULL;
    for (int n = 0; n < MP_MAX_PLANES; n++)
        planes[n] = NULL;
    gl_end_hw_frame(ctx);

    enum AVPixelFormat sw_format;
    int num_planes = 2;
    switch (imgfmt) {
    case IMGFMT_BGRA:
        sw_format = AV_PIX_FMT_BGRA;
        num_planes = 1;
        break;
    case IMGFMT_NV12:
        sw_format = AV_PIX_FMT_NV12;
        break;
    case IMGFMT_P010:
        sw_format = AV_PIX_FMT_P010;
        break;
    default:
        return NULL;
    }
    if (num_planes > 1 && ((w | h) & 1))
        return NULL;

    if (!init_hw_pool(p, sw_format, w, h))
        goto error;
    frame = av_frame_alloc();
    if (!frame || av_hwframe_get_buffer(p->hw_pool, frame, 0) < 0)
        goto error;
    frame->sample_aspect_ratio = (AVRational){1, 1};
    img = mp_image_from_av_frame(frame);
    av_frame_free(&frame);
    if (!img)
        goto error;

    for (int n = 0; n < num_planes; n++) {
        int shift = n ? 1 : 0;
        planes[n] = wrap_plane(ctx, (ID3D11Texture2D *)img->planes[0],
                               (intptr_t)img->planes[1], n,
                               w >> shift, h >> shift);
        if (!planes[n])
            goto error;
    }
    return img;

error:
    mp_verbose(ctx->log, "Could not allocate an ANGLE %s hardware render "
               "target.\n", mp_imgfmt_to_name(imgfmt));
    for (int n = 0; n < MP_MAX_PLANES; n++)
        planes[n] = NULL;
    gl_end_hw_frame(ctx);
    av_frame_free(&frame);
    talloc_free(img);
    return NULL;
}

// Hardware output needs EGL images of D3D11 textures, and GLES 3.0 for
// vf_gpu's YUV conversion shaders.
static void init_hw_output(struct offscreen_ctx *ctx)
{
    struct gl_offscreen_ctx *p = ctx->priv;
    if (p->gl.es < 300)
        return;
    const char *exts = eglQueryString(p->egl_display, EGL_EXTENSIONS);
    if (!gl_check_extension(exts, "EGL_ANGLE_image_d3d11_texture") ||
        !gl_check_extension(exts, "EGL_KHR_image_base") ||
        !gl_check_extension(p->gl.extensions, "GL_OES_EGL_image"))
        return;
    p->CreateImageKHR = (void *)eglGetProcAddress("eglCreateImageKHR");
    p->DestroyImageKHR = (void *)eglGetProcAddress("eglDestroyImageKHR");
    p->EGLImageTargetTexture2DOES =
        (void *)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (!p->CreateImageKHR || !p->DestroyImageKHR ||
        !p->EGLImageTargetTexture2DOES)
        return;
    ctx->get_hw_frame_ra = gl_get_hw_frame;
    ctx->end_hw_frame = gl_end_hw_frame;
}
#endif

static void gl_ctx_destroy(void *p)
{
    struct offscreen_ctx *ctx = p;
    struct gl_offscreen_ctx *gl = ctx->priv;

    if (gl->egl_context)
        eglMakeCurrent(gl->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                       gl->egl_context);

#if HAVE_D3D_HWACCEL
    if (ctx->ra)
        gl_end_hw_frame(ctx);
    av_buffer_unref(&gl->hw_pool);
#endif

    // Clean up any potentially left-over debug callback
    if (ctx->ra)
        ra_gl_set_debug(ctx->ra, false);
    ra_free(&ctx->ra);

    if (gl->egl_context) {
        eglMakeCurrent(gl->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                       EGL_NO_CONTEXT);
        eglDestroyContext(gl->egl_display, gl->egl_context);
    }
    gl->egl_context = EGL_NO_CONTEXT;

    // Release EGL resources before reporting live D3D11 objects.
    d3d11_device_destroy(ctx);
}

static void gl_ctx_debug_marker(struct offscreen_ctx *ctx, const char *msg)
{
    struct gl_offscreen_ctx *gl = ctx->priv;
    if (gl->iqueue)
        mp_d3d11_debug_marker(ctx->log, gl->iqueue, msg);
}

static bool gl_ctx_set_context(struct offscreen_ctx *ctx, bool enable)
{
    struct gl_offscreen_ctx *gl = ctx->priv;
    EGLContext c = enable ? gl->egl_context : EGL_NO_CONTEXT;

    if (!eglMakeCurrent(gl->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) {
        MP_ERR(ctx, "Could not make EGL context current.\n");
        return false;
    }
    return true;
}

static bool context_init(struct offscreen_ctx *ctx)
{
    struct gl_offscreen_ctx *gl = ctx->priv;

    if (!eglInitialize(gl->egl_display, NULL, NULL))
    {
        MP_ERR(ctx, "Could not initialize EGL.\n");
        return false;
    }

    const char *exts = eglQueryString(gl->egl_display, EGL_EXTENSIONS);
    if (exts)
        MP_DBG(ctx, "EGL extensions: %s\n", exts);
    return true;
}

static struct offscreen_ctx *gl_offscreen_ctx_create(struct mpv_global *global,
                                                     struct mp_log *log)
{
    struct offscreen_ctx *ctx = talloc(NULL, struct offscreen_ctx);
    struct gl_offscreen_ctx *gl = talloc_zero(ctx, struct gl_offscreen_ctx);
    *ctx = (struct offscreen_ctx){
        .log = log,
        .priv = gl,
        .set_context = gl_ctx_set_context,
        .debug_marker = gl_ctx_debug_marker,
    };

    if (!angle_load())
    {
        mp_verbose(log, "Failed to load LIBEGL.DLL\n");
        goto error;
    }
    talloc_set_destructor(ctx, gl_ctx_destroy);

    // The EGL helper requires an ra_ctx; provide a stub with renderer options.
    struct ra_ctx_opts *ctx_opts = mp_get_config_group(ctx, global, &ra_ctx_conf);
    struct ra_ctx ractx = {
        .log = ctx->log,
        .global = global,
        .opts = *ctx_opts,
    };
    talloc_free(ctx_opts);

    // Create the underlying EGL device implementation
    struct angle_opts *angle_opts = mp_get_config_group(ctx, global, &angle_conf);
    bool context_ok = d3d11_device_create(ctx, ractx.opts.debug, angle_opts);
    talloc_free(angle_opts);
    if (context_ok)
    {
        MP_VERBOSE(ctx, "Using Direct3D 11\n");
        context_ok = context_init(ctx);
    }
    if (!context_ok)
    {
        MP_ERR(ctx, "Could not initialise offscreen context.\n");
        goto error;
    }

    if (!mpegl_create_context(&ractx, gl->egl_display, &gl->egl_context,
                              &gl->egl_config))
    {
        MP_FATAL(ctx, "Could not create EGL context!\n");
        goto error;
    }

    if (!eglMakeCurrent(gl->egl_display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                        gl->egl_context))
    {
        MP_ERR(ctx, "Could not make EGL context current.\n");
        goto error;
    }

    mpegl_load_functions(&gl->gl, ctx->log);

    ctx->ra = ra_create_gl(&gl->gl, ctx->log);
    if (!ctx->ra)
        goto error;

#if HAVE_D3D_HWACCEL
    init_hw_output(ctx);
#endif

    if (!gl_ctx_set_context(ctx, false))
        goto error;

    return ctx;

error:
    talloc_free(ctx);
    return NULL;
}

const struct offscreen_context offscreen_angle = {
    .api = "angle",
    .offscreen_ctx_create = gl_offscreen_ctx_create};
