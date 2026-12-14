// launch_probe.py tests=crta: common runtime arguments and the core's own coordinates, as a kernel sees them
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    volatile uint32_t* const o = reinterpret_cast<volatile uint32_t*>(get_common_arg_val<uint32_t>(0));
    o[0] = get_common_arg_val<uint32_t>(1);
    o[1] = get_absolute_logical_x();
    o[2] = get_absolute_logical_y();
    o[3] = my_x[0];
    o[4] = my_y[0];
    o[5] = my_x[1];
    o[6] = my_y[1];
    o[7] = get_common_arg_val<uint32_t>(2 + get_absolute_logical_x());
}
