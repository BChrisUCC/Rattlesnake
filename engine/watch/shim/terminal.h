/* Gives the terminal back as it was. A signal's handler may call it. */
#include <stdint.h>
void terminal_restore(void);
uint32_t terminal_raw(void);
