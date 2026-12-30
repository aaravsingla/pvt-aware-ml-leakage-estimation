# Gate leakage in the slides' per-device form

Slide 15 writes a gate's leakage per input pattern as a sum of per-device terms,
`Isub(...) + Igate(...) + Ibody(...)`. Below is that form for every gate and pattern of this project.
Each term is one ML model evaluation at that device's terminal voltages and the corner's T and VDD.

How the reported leakage is actually computed: the project's four per-transistor models give
Id, Ig, Is, Ib, and the gate leakage is the supply power over VDD,
`I_leak = (1/VDD) * sum_devices [ -(Vd-Vs)*Id - (Vg-Vs)*Ig - (Vb-Vs)*Ib ]` (05_gate_ml.py, `combine`).
The Isub / Igate / Ibody components below are the diagnostic split used in `results/gate_components.csv`:
Isub = min(|Id|, |Is|) of OFF devices, Igate = sum |Ig|, Ibody = sum |Ib|.

Terms: Isub only for an OFF device's channel; Igate and Ibody for every device (the slides'
`k*Igate(...)`, `k*Ibody(...)` multipliers are the repeated identical devices, listed one by one here).
x / y = stack intermediate node (solved by SPICE, or by KCL in the standalone mode);
out / n1 are at their logic level to within ~1e-8 V.

## Component sum vs SPICE (3,600 gate rows, spec method)

Ratio = (Isub + Igate + Ibody) / SPICE leakage. It is close to 1 except when two OFF devices sit in
series (NAND2 '00', NOR2 '11', and the AND2 '00' / OR2 '11' that contain them): the stack carries one
current, but the Isub component counts it once per OFF device, so the sum over-counts. The reported
leakage (power form) does not have this problem; only the component split does.

| Gate | Inputs | median | p5 | p95 |
|---|---|---|---|---|
| INV | 0 | 0.998 | 0.961 | 1.017 |
| INV | 1 | 1.000 | 0.961 | 1.025 |
| NAND2 | 00 | 1.262 | 1.005 | 1.870 |
| NAND2 | 01 | 0.992 | 0.965 | 1.004 |
| NAND2 | 10 | 0.993 | 0.954 | 1.006 |
| NAND2 | 11 | 0.994 | 0.962 | 1.007 |
| NOR2 | 00 | 1.001 | 0.965 | 1.017 |
| NOR2 | 01 | 1.001 | 0.967 | 1.016 |
| NOR2 | 10 | 0.998 | 0.966 | 1.017 |
| NOR2 | 11 | 1.206 | 1.001 | 1.936 |
| AND2 | 00 | 1.063 | 1.001 | 1.476 |
| AND2 | 01 | 0.992 | 0.968 | 1.006 |
| AND2 | 10 | 0.995 | 0.966 | 1.009 |
| AND2 | 11 | 0.994 | 0.969 | 1.007 |
| OR2 | 00 | 1.001 | 0.966 | 1.015 |
| OR2 | 01 | 0.998 | 0.968 | 1.013 |
| OR2 | 10 | 0.998 | 0.969 | 1.015 |
| OR2 | 11 | 1.082 | 1.001 | 1.618 |

## Per-device terms

### INV, inputs "0"

```
when "0" => Leakage =
  // mpinv (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mninv (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```

### INV, inputs "1"

```
when "1" => Leakage =
  // mpinv (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mninv (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### NAND2, inputs "00"

```
when "00" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=x, Vs=0, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=x, Vs=0, T)
  + Ibody(nmos_off, W=90nm, Vd=x, Vs=0, T)
```

### NAND2, inputs "01"

```
when "01" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=x, Vs=0, T)
  + Ibody(nmos_on, W=90nm, Vd=x, Vs=0, T)
```

### NAND2, inputs "10"

```
when "10" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_on, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=x, Vs=0, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=x, Vs=0, T)
  + Ibody(nmos_off, W=90nm, Vd=x, Vs=0, T)
```

### NAND2, inputs "11"

```
when "11" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=0, Vs=x, T)
  + Ibody(nmos_on, W=90nm, Vd=0, Vs=x, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=x, Vs=0, T)
  + Ibody(nmos_on, W=90nm, Vd=x, Vs=0, T)
```

### NOR2, inputs "00"

```
when "00" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_on, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=Vdd, Vs=y, T)
  + Ibody(pmos_on, W=180nm, Vd=Vdd, Vs=y, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```

### NOR2, inputs "01"

```
when "01" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_on, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=0, Vs=y, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=0, Vs=y, T)
  + Ibody(pmos_off, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=0, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=0, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### NOR2, inputs "10"

```
when "10" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=0, Vs=y, T)
  + Ibody(pmos_on, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=0, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=0, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=0, Vs=0, T)
```

### NOR2, inputs "11"

```
when "11" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=0, Vs=y, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=0, Vs=y, T)
  + Ibody(pmos_off, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### AND2, inputs "00"

```
when "00" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=x, Vs=0, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=x, Vs=0, T)
  + Ibody(nmos_off, W=90nm, Vd=x, Vs=0, T)
  // mpinv (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mninv (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### AND2, inputs "01"

```
when "01" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_off, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=x, Vs=0, T)
  + Ibody(nmos_on, W=90nm, Vd=x, Vs=0, T)
  // mpinv (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mninv (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### AND2, inputs "10"

```
when "10" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=Vdd, Vs=x, T)
  + Ibody(nmos_on, W=90nm, Vd=Vdd, Vs=x, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=90nm, Vd=x, Vs=0, T)
  + Igate(nmos_off, W=90nm, Vg=0, Vd=x, Vs=0, T)
  + Ibody(nmos_off, W=90nm, Vd=x, Vs=0, T)
  // mpinv (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mninv (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### AND2, inputs "11"

```
when "11" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=0, Vs=x, T)
  + Ibody(nmos_on, W=90nm, Vd=0, Vs=x, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=90nm, Vg=Vdd, Vd=x, Vs=0, T)
  + Ibody(nmos_on, W=90nm, Vd=x, Vs=0, T)
  // mpinv (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mninv (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```

### OR2, inputs "00"

```
when "00" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_on, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=Vdd, Vs=y, T)
  + Ibody(pmos_on, W=180nm, Vd=Vdd, Vs=y, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  // mpinv (pmos, OFF)
  + Isub(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  + Igate(pmos_off, W=90nm, Vg=Vdd, Vd=0, Vs=Vdd, T)
  + Ibody(pmos_off, W=90nm, Vd=0, Vs=Vdd, T)
  // mninv (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
```

### OR2, inputs "01"

```
when "01" => Leakage =
  // mpa (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_on, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=0, Vs=y, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=0, Vs=y, T)
  + Ibody(pmos_off, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=0, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=0, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mpinv (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mninv (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```

### OR2, inputs "10"

```
when "10" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, ON)
  + Igate(pmos_on, W=180nm, Vg=0, Vd=0, Vs=y, T)
  + Ibody(pmos_on, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=0, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=0, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=0, Vs=0, T)
  // mpinv (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mninv (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```

### OR2, inputs "11"

```
when "11" => Leakage =
  // mpa (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=y, Vs=Vdd, T)
  + Ibody(pmos_off, W=180nm, Vd=y, Vs=Vdd, T)
  // mpb (pmos, OFF)
  + Isub(pmos_off, W=180nm, Vd=0, Vs=y, T)
  + Igate(pmos_off, W=180nm, Vg=Vdd, Vd=0, Vs=y, T)
  + Ibody(pmos_off, W=180nm, Vd=0, Vs=y, T)
  // mna (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mnb (nmos, ON)
  + Igate(nmos_on, W=45nm, Vg=Vdd, Vd=0, Vs=0, T)
  + Ibody(nmos_on, W=45nm, Vd=0, Vs=0, T)
  // mpinv (pmos, ON)
  + Igate(pmos_on, W=90nm, Vg=0, Vd=Vdd, Vs=Vdd, T)
  + Ibody(pmos_on, W=90nm, Vd=Vdd, Vs=Vdd, T)
  // mninv (nmos, OFF)
  + Isub(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
  + Igate(nmos_off, W=45nm, Vg=0, Vd=Vdd, Vs=0, T)
  + Ibody(nmos_off, W=45nm, Vd=Vdd, Vs=0, T)
```
