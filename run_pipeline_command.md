docker run --rm -it ^
-v <PATH_TO_PROJECT_ROOT>:/app" ^
tensemble:1.0 ^
python /app/tensemble.py ^
--features_file /app/Final_Features.csv ^
--train_neg /app/gene_list_negative_Training-Data.txt ^
--train_pos /app/gene_list_positive_Training-Data.txt ^
--test /app/Homo_sapiens.gene_info-Testing-Data.txt ^
--output_file /app/Results ^
--scaler MinMax ^
--metric f1 ^
--cv 3 ^
--cv_repeats 16