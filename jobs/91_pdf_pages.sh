#!/bin/bash
#BSUB -q compbio
#BSUB -n 1
#BSUB -R "rusage[mem=4000]"
#BSUB -W 0:15
#BSUB -J crc_pdfpages
#BSUB -o /path/to/crc_wsi_repr/logs/%J.pdfpages.out
#BSUB -e /path/to/crc_wsi_repr/logs/%J.pdfpages.err
# Render selected pages of paper/qa/main.pdf to PNG for layout QA. PAGES="5 18 ..." set by the caller.
source /path/to/crc_wsi_repr/jobs/common.sh
activate_env
cd /path/to/crc_wsi_repr/paper/qa && rm -f p*.png
if command -v pdftoppm >/dev/null; then
  for p in $PAGES; do pdftoppm -r 120 -png -f $p -l $p -singlefile main.pdf p$p; done
else
  python -c "
import fitz
d = fitz.open('main.pdf')
for p in '$PAGES'.split():
    d[int(p)-1].get_pixmap(dpi=120).save('p%s.png' % p)
"
fi
ls p*.png | wc -l
