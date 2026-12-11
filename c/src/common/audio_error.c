#include "audio_error.h"

/* API 合成码的内层模块归属，用于打印可读文本。 */
static const char *audio_error_api_stage(int inner) {
    if (inner <= AUDIO_FFT_ERROR_BASE && inner > AUDIO_AINR_ERROR_BASE) {
        return "api: fft stage failed";
    }
    if (inner <= AUDIO_AINR_ERROR_BASE && inner > AUDIO_AGC_ERROR_BASE) {
        return "api: ainr stage failed";
    }
    if (inner <= AUDIO_AGC_ERROR_BASE && inner > AUDIO_COMMON_ERROR_BASE) {
        return "api: agc stage failed";
    }
    if (inner <= AUDIO_COMMON_ERROR_BASE && inner > AUDIO_WAV_ERROR_BASE) {
        return "api: common stage failed";
    }
    if (inner <= AUDIO_WAV_ERROR_BASE && inner > AUDIO_APP_ERROR_BASE) {
        return "api: wav stage failed";
    }
    if (inner <= AUDIO_APP_ERROR_BASE && inner > AUDIO_API_ERROR_BASE) {
        return "api: app stage failed";
    }
    return "api: stage failed";
}

const char *audio_error_str(int code) {
    switch (code) {
        case AUDIO_OK:
            return "ok";
        /* FFT */
        case AUDIO_FFT_ERROR_PARAM:
            return "fft: invalid parameter";
        case AUDIO_FFT_ERROR_STATE:
            return "fft: invalid state";
        case AUDIO_FFT_ERROR_CAPACITY:
            return "fft: capacity exceeded";
        case AUDIO_FFT_ERROR_MEM:
            return "fft: out of memory";
        /* AINR */
        case AUDIO_AINR_ERROR_PARAM:
            return "ainr: invalid parameter";
        case AUDIO_AINR_ERROR_IO:
            return "ainr: io failure";
        case AUDIO_AINR_ERROR_FORMAT:
            return "ainr: invalid model format";
        case AUDIO_AINR_ERROR_MEM:
            return "ainr: out of memory";
        /* AGC */
        case AUDIO_AGC_ERROR_PARAM:
            return "agc: invalid parameter";
        /* COMMON */
        case AUDIO_COMMON_ERROR_PARAM:
            return "common: invalid parameter";
        case AUDIO_COMMON_ERROR_MEM:
            return "common: out of memory";
        /* WAV */
        case AUDIO_WAV_ERROR_PARAM:
            return "wav: invalid parameter";
        case AUDIO_WAV_ERROR_IO:
            return "wav: io failure";
        case AUDIO_WAV_ERROR_FORMAT:
            return "wav: invalid format";
        case AUDIO_WAV_ERROR_MEM:
            return "wav: out of memory";
        case AUDIO_WAV_ERROR_UNSUPPORTED:
            return "wav: unsupported format";
        /* APP */
        case AUDIO_APP_ERROR_PARAM:
            return "app: invalid parameter";
        case AUDIO_APP_ERROR_STATE:
            return "app: invalid state";
        case AUDIO_APP_ERROR_MEM:
            return "app: out of memory";
        case AUDIO_APP_ERROR_UNSUPPORTED:
            return "app: unsupported configuration";
        /* API */
        case AUDIO_API_ERROR_PARAM:
            return "api: invalid parameter";
        case AUDIO_API_ERROR_MEM:
            return "api: out of memory";
        default:
            break;
    }
    /* API 合成码：AUDIO_API_ERROR_BASE + 内层错误码 */
    if (code <= AUDIO_API_ERROR_BASE) return audio_error_api_stage(code - AUDIO_API_ERROR_BASE);
    return "unknown error";
}
