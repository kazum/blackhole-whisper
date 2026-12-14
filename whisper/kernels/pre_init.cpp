// Once per encoder run: the word behind the slot that outlives the programs (enc_fc1.py: Pre) says "holds nothing".
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
void kernel_main() { reinterpret_cast<volatile uint32_t*>(get_arg_val<uint32_t>(0))[0] = 0; }
