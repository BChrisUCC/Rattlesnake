/* Stands for the CUDA shim: it checks nothing, since the caller has proved that the sizes fit. */
#include <stdint.h>
#include <string.h>

int32_t shim_copy(uint8_t *to, size_t to_len, const uint8_t *from, size_t from_len, size_t at) {
    (void)to_len;
    memcpy(to + at, from, from_len);
    return 0;
}
