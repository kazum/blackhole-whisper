#!/bin/bash
# thermal_sampler.sh <logfile>: one line per second: time, AICLK [MHz], ASIC temperature [mC], power [uW], current [mA], vcore [mV]
h=$(for x in /sys/class/hwmon/hwmon*; do [ "$(cat $x/name)" = blackhole ] && echo $x; done)
while :; do echo "$(date +%s.%N | cut -c1-14) $(cat '/sys/class/tenstorrent/tenstorrent!0/tt_aiclk') $(cat $h/temp1_input) $(cat $h/power1_input) $(cat $h/curr1_input) $(cat $h/in0_input)"; sleep 1; done > "$1" 2>&1
