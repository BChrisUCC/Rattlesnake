// Load, heat and power of the cards, from NVIDIA's management library. It comes with the driver and is only looked for at run time, so without
// it these numbers are missing and nothing else is. No call here makes a CUDA context or waits for a card.
#include "shim.h"
#include <dlfcn.h>
#include <mutex>
#include <nvml.h>
#include <string.h>

static constexpr int CARDS = 8;

struct Library {
    decltype(&nvmlInit_v2) init;
    decltype(&nvmlDeviceGetHandleByPciBusId_v2) by_bus;
    decltype(&nvmlDeviceGetUtilizationRates) load;
    decltype(&nvmlDeviceGetTemperature) heat;
    decltype(&nvmlDeviceGetPowerUsage) power;
    decltype(&nvmlDeviceGetEnforcedPowerLimit) limit;
    decltype(&nvmlDeviceGetMemoryInfo) memory;
    decltype(&nvmlDeviceGetName) name;
    decltype(&nvmlSystemGetDriverVersion) driver;
    bool works;
};
static std::mutex nvml_lock;
static nvmlDevice_t handles[CARDS];
static bool found[CARDS];

static const Library &library() {
    static const Library own = [] {
        Library l = {};
        void *file = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!file) return l;
        l.init = (decltype(l.init))dlsym(file, "nvmlInit_v2");
        l.by_bus = (decltype(l.by_bus))dlsym(file, "nvmlDeviceGetHandleByPciBusId_v2");
        l.load = (decltype(l.load))dlsym(file, "nvmlDeviceGetUtilizationRates");
        l.heat = (decltype(l.heat))dlsym(file, "nvmlDeviceGetTemperature");
        l.power = (decltype(l.power))dlsym(file, "nvmlDeviceGetPowerUsage");
        l.limit = (decltype(l.limit))dlsym(file, "nvmlDeviceGetEnforcedPowerLimit");
        l.memory = (decltype(l.memory))dlsym(file, "nvmlDeviceGetMemoryInfo");
        l.name = (decltype(l.name))dlsym(file, "nvmlDeviceGetName");
        l.driver = (decltype(l.driver))dlsym(file, "nvmlSystemGetDriverVersion");
        l.works = l.init && l.by_bus && l.init() == NVML_SUCCESS;
        return l;
    }();
    return own;
}

// CUDA and this library can count the cards in another order, so a card is found by its place on the PCI bus. With the lock.
static bool handle(int device, nvmlDevice_t *it) {
    if (device < 0 || device >= CARDS || !library().works) return false;
    if (!found[device]) {
        char bus[32];
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (library().by_bus(bus, &handles[device]) != NVML_SUCCESS) return false;
        found[device] = true;
    }
    *it = handles[device];
    return true;
}

extern "C" {

// Which of the others are known, as bits from the lowest on. Then the load in percent, the heat in degrees Celsius, the power and its limit in
// milliwatts, and the used and all bytes. 1 if nothing is known of the card.
uint32_t shim_card_state(int32_t device, uint64_t *values, size_t len) {
    if (len < 7) return 1;
    for (size_t i = 0; i < len; i++) values[i] = 0;
    std::lock_guard<std::mutex> own(nvml_lock);
    nvmlDevice_t card;
    if (!handle(device, &card)) return 1;
    const Library &l = library();
    nvmlUtilization_t load;
    unsigned number;
    nvmlMemory_t memory;
    if (l.load && l.load(card, &load) == NVML_SUCCESS) { values[0] |= 1; values[1] = load.gpu; }
    if (l.heat && l.heat(card, NVML_TEMPERATURE_GPU, &number) == NVML_SUCCESS) { values[0] |= 2; values[2] = number; }
    if (l.power && l.power(card, &number) == NVML_SUCCESS) { values[0] |= 4; values[3] = number; }
    if (l.limit && l.limit(card, &number) == NVML_SUCCESS) { values[0] |= 8; values[4] = number; }
    if (l.memory && l.memory(card, &memory) == NVML_SUCCESS) { values[0] |= 48; values[5] = memory.used; values[6] = memory.total; }
    return 0;
}

// The name of a card, or below 0 the version of the driver. Gives its length, 0 if it isn't known.
uint32_t shim_card_name(int32_t device, uint8_t *text, size_t len) {
    std::lock_guard<std::mutex> own(nvml_lock);
    const Library &l = library();
    char name[NVML_DEVICE_NAME_V2_BUFFER_SIZE] = {};
    if (!l.works) return 0;
    if (device < 0) {
        if (!l.driver || l.driver(name, sizeof name) != NVML_SUCCESS) return 0;
    } else {
        nvmlDevice_t card;
        if (!handle(device, &card) || !l.name || l.name(card, name, sizeof name) != NVML_SUCCESS) return 0;
    }
    size_t own_len = strnlen(name, sizeof name);
    if (own_len > len) own_len = len;
    memcpy(text, name, own_len);
    return (uint32_t)own_len;
}

}
