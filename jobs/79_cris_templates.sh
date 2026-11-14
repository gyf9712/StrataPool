#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=4000]"
#BSUB -W 0:20
#BSUB -J crc_cris
#BSUB -o /path/to/crc_wsi_repr/logs/%J.cris.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.cris.err
# CRIS templates (Isella et al. 2017) from the CMScaller repository, converted to CSV. No scores.
module load R/4.4.0
D=/path/to/crc_wsi_repr/data/raw/cris
mkdir -p $D
cd $D
Rscript -e 'u <- "https://raw.githubusercontent.com/Lothelab/CMScaller/master/data/templates.CRIS.rda"; download.file(u, "templates.CRIS.rda", mode = "wb"); load("templates.CRIS.rda"); str(templates.CRIS); print(table(templates.CRIS$class)); write.csv(templates.CRIS, "templates_CRIS.csv", row.names = FALSE)' > /path/to/crc_wsi_repr/idea-stage/CRIS_TEMPLATES.txt 2>&1
md5sum templates.CRIS.rda >> /path/to/crc_wsi_repr/idea-stage/CRIS_TEMPLATES.txt
