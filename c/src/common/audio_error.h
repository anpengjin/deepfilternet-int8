#ifndef AUDIO_ERROR_H
#define AUDIO_ERROR_H

/* 统一前缀：audio_ + 模块前缀(error_)
 * 全局错误码字典。分段规则：
 *   - AUDIO_OK(0) 表示成功，负数为错误；
 *   - 每个模块独占 1000 个编号：模块错误码 = 模块基址 - 序号，
 *     如 FFT 模块 -1001/-1002，AINR 模块 -2001/-2002；
 *   - 跨模块上抛时由外层合成：外层基址 + 内层错误码，
 *     如 API 调 FFT 失败：-10000 + (-1001) = -11001；
 *   - 模块内部只返回本模块错误码、不打印，由调用方统一转文本。 */

enum {
    AUDIO_OK = 0
};

/* 各模块错误码基址（互不重叠，段宽 1000） */
#define AUDIO_FFT_ERROR_BASE (-1000)    /* FFT/STFT 模块 */
#define AUDIO_AINR_ERROR_BASE (-2000)   /* int8 降噪模型模块 */
#define AUDIO_AGC_ERROR_BASE (-3000)    /* AGC 模块 */
#define AUDIO_COMMON_ERROR_BASE (-4000) /* 共享上下文/谱环 */
#define AUDIO_WAV_ERROR_BASE (-5000)    /* WAV 读写 */
#define AUDIO_APP_ERROR_BASE (-6000)    /* CLI 应用层 */
#define AUDIO_API_ERROR_BASE (-10000)   /* 统一 API 层（子模块错误码叠加此基址） */

/* FFT/STFT 模块 */
typedef enum {
    AUDIO_FFT_ERROR_PARAM = AUDIO_FFT_ERROR_BASE - 1,    /* -1001 参数/维度非法 */
    AUDIO_FFT_ERROR_STATE = AUDIO_FFT_ERROR_BASE - 2,    /* -1002 状态非法：已冲刷/反射不足 */
    AUDIO_FFT_ERROR_CAPACITY = AUDIO_FFT_ERROR_BASE - 3, /* -1003 谱环或输出缓冲不足 */
    AUDIO_FFT_ERROR_MEM = AUDIO_FFT_ERROR_BASE - 4       /* -1004 内存池分配失败 */
} AudioFftError;

/* int8 降噪模型模块 */
typedef enum {
    AUDIO_AINR_ERROR_PARAM = AUDIO_AINR_ERROR_BASE - 1,  /* -2001 参数/维度非法 */
    AUDIO_AINR_ERROR_IO = AUDIO_AINR_ERROR_BASE - 2,     /* -2002 参数包读写失败 */
    AUDIO_AINR_ERROR_FORMAT = AUDIO_AINR_ERROR_BASE - 3, /* -2003 参数包格式/版本不匹配 */
    AUDIO_AINR_ERROR_MEM = AUDIO_AINR_ERROR_BASE - 4     /* -2004 内存池分配失败 */
} AudioAinrError;

/* AGC 模块 */
typedef enum {
    AUDIO_AGC_ERROR_PARAM = AUDIO_AGC_ERROR_BASE - 1 /* -3001 参数非法 */
} AudioAgcError;

/* 共享上下文/谱环 */
typedef enum {
    AUDIO_COMMON_ERROR_PARAM = AUDIO_COMMON_ERROR_BASE - 1, /* -4001 参数/维度非法 */
    AUDIO_COMMON_ERROR_MEM = AUDIO_COMMON_ERROR_BASE - 2    /* -4002 内存池分配失败 */
} AudioCommonError;

/* WAV 读写 */
typedef enum {
    AUDIO_WAV_ERROR_PARAM = AUDIO_WAV_ERROR_BASE - 1,       /* -5001 参数非法 */
    AUDIO_WAV_ERROR_IO = AUDIO_WAV_ERROR_BASE - 2,          /* -5002 文件读写失败 */
    AUDIO_WAV_ERROR_FORMAT = AUDIO_WAV_ERROR_BASE - 3,      /* -5003 WAV 头格式非法 */
    AUDIO_WAV_ERROR_MEM = AUDIO_WAV_ERROR_BASE - 4,         /* -5004 内存不足 */
    AUDIO_WAV_ERROR_UNSUPPORTED = AUDIO_WAV_ERROR_BASE - 5  /* -5005 非 16 kHz 单声道 16 bit */
} AudioWavError;

/* CLI 应用层 */
typedef enum {
    AUDIO_APP_ERROR_PARAM = AUDIO_APP_ERROR_BASE - 1,       /* -6001 参数非法 */
    AUDIO_APP_ERROR_STATE = AUDIO_APP_ERROR_BASE - 2,       /* -6002 产出样本数与输入不符 */
    AUDIO_APP_ERROR_MEM = AUDIO_APP_ERROR_BASE - 3,         /* -6003 内存不足 */
    AUDIO_APP_ERROR_UNSUPPORTED = AUDIO_APP_ERROR_BASE - 4  /* -6004 采样率不是 16 kHz */
} AudioAppError;

/* 统一 API 层自身错误码；子模块失败时对外返回 AUDIO_API_ERROR_BASE + 内层错误码 */
typedef enum {
    AUDIO_API_ERROR_PARAM = AUDIO_API_ERROR_BASE - 1, /* -10001 参数/配置非法 */
    AUDIO_API_ERROR_MEM = AUDIO_API_ERROR_BASE - 2    /* -10002 内存池或内存规划失败 */
} AudioApiError;

/* 错误码转可读文本（用于日志）。
 * 参数：code 任意错误码（AUDIO_OK 也支持，含 API 合成的叠加码）。
 * 返回：常量字符串；未知码返回 "unknown error"。 */
const char *audio_error_str(int code);

#endif
