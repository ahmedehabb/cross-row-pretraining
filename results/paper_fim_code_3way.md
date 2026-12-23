# Run 2: Zero-Sentinel Dense Grid2D FIM vs. Standard `<PRE><SUF><MID>` PSM FIM on Real Python Code (210M Tokens, 8× H100)

| Mode | Wall (s) | tok/s | Python NTP Loss | Python BPB | Held-Out FIM NLL | Held-Out FIM Top-1 Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ntp_only` | 187.9s | 1116k | 1.0805 | 0.6922 | **1.2995** | **77.0%** |
| `standard_psm` | 187.6s | 1118k | 1.0776 | 0.6903 | **4.6852** | **37.0%** |
| `grid2d_fim` | 183.0s | 1146k | 1.1759 | 0.7533 | **2.5839** | **58.0%** |
