#!/bin/bash

./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_20260*.nc" &&
echo "Vettweiss was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/sinthern/MWR_1C01_sinthern_20260*.nc" &&
echo "Sinthern was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/aachen/MWR_1C01_aachen_20260*.nc" &&
echo "Aachen was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/airport/MWR_1C01_airport_20260*.nc" &&
echo "Airport was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/foghat/MWR_1C01_XXX_20260*.nc" &&
echo "Cologne was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/juelich/sups_joy_mwr00_l1_tb_p00_20260*.nc" &&
echo "Jülich was processed successfully!"
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/mecken/MWR_1C01_meckenheim_20260*.nc" &&
echo "Meckenheim was processed successfully!"
