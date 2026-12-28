// The time zone of this computer, which Rattle's library doesn't know.
#include <time.h>

// Seconds that the time here is ahead of UTC at a moment, which is given in seconds since 1970.
int watch_zone(long long at) {
    time_t own = (time_t)at;
    struct tm told;
    return localtime_r(&own, &told) ? (int)told.tm_gmtoff : 0;
}

// The zone may have been changed since the program began.
int watch_zone_again(void) {
    tzset();
    return 0;
}
