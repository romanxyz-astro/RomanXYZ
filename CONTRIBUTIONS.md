# RomanXYZ contributions and acknowledgements

*Mapping the three-dimensional Universe with Roman grism spectroscopy*

RomanXYZ has benefited from software development, scientific guidance, validation, and community feedback. This page
summarizes those contributions; detailed technical records are maintained separately.

## Core development

Yongda Zhu, Minghao Yue, and Jiani Ding co-lead this effort.

- **Yongda Zhu** led the overall design and development of RomanXYZ, including the pipeline architecture, imaging and
  grism reduction, optical calibration, spectral extraction, validation, and data products. YZ also developed the
  associated calibration tools and data portal. The development of this pipeline has benefited from the assistance of
  Claude Code Opus-5.5 and Codex GPT-5.6 Sol. The production code has been reviewed and verified by Y.Z.
- **Minghao Yue** contributed to design discussions and to methods for matched-filter emission-line detection, quality
  assessment, line ownership, and efficient spectral extraction.
- **Jiani Ding** contributed to design discussions and to machine-learning approaches to emission-line identification
  and validation, including foundation models and image-to-spectrum association features.

## Science and overall design

**Xiaohui Fan, Eiichi Egami, George D. Becker, Tim Eifler, and Fabian Hervas-Peters** provided scientific guidance and
technical discussions that helped shape the pipeline, validation strategy, and Roman science applications.

## Additional contributions

**Arshia Akhtarkavan** contributed to the earlier imaging workflow; **Yongming Liang** carried out independent tests and
provided feedback on calibration, background treatment, and line measurements; **Yichen Liu, Zheng Ma, and Junyu Zhang**
contributed scientific test cases and validation of selected pipeline products.

The related SAPPHIRES and RomanXYZ data-portal and visual-inspection workflows also benefited from feedback and testing
by **Arshia Akhtarkavan, Eiichi Egami, Jiani Ding, Minghao Yue, Yichen Liu, Zheng Ma, Junyu Zhang, Katherine Panebianco,
Maria Pudoka, Dávid Puskás, and Christopher N. A. Willmer**.

## Acknowledgements

We thank **Fengwu Sun, Yoshi Fudamoto, George Rieke, and Marcia Rieke** for helpful discussions on JWST imaging and grism
data reduction. RomanXYZ builds on SAPPHIRES and a range of community software and publicly available Roman and ancillary
datasets; relevant packages and datasets are cited in the pipeline documentation and science papers.

## Acknowledging RomanXYZ

If you use RomanXYZ or its data products, please consider including the following statement:

> This work made use of RomanXYZ, a pipeline for Roman grism spectroscopy developed by Y. Zhu, M. Yue, J. Ding, et al.
> We thank the RomanXYZ team for developing RomanXYZ and making it publicly available.
