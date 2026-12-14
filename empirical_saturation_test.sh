#!/bin/bash

./run_qc_batches.sh -n 1 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out01
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 2 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out02
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 3 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out03
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 4 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out04
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 5 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out05
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 6 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out06
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 7 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out07
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 8 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out08
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 9 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out09
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 10 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out10
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 11 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out11
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 12 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out12
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*
./run_qc_batches.sh -n 13 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out13
rm /home/aki/Quality-control_for_TBs/output/*vettweiss* 
./run_qc_batches.sh -n 14 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_202606*.nc" ;
cp -r /home/aki/Quality-control_for_TBs/output/* ~/Desktop/out14
rm /home/aki/Quality-control_for_TBs/output/*vettweiss*

#######################
./run_qc_batches.sh -n 5 "/home/aki/PhD_data/vitII_data/MWR/vettweiss/MWR_1C01_vettweiss_20260*.nc" &&
echo "Vettweiss was processed successfully!"
