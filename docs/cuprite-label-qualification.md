# Cuprite label qualification: source audit, not a pixel label manifest

Reviewed 2026-12-11. Scope: public-source metadata only. No raster, map, spectral array or sample files downloaded or redistributed. No image registration, labels assigned, training, INT8 export or final holdout access. The 1997 scene remains development-only.

## Evidence hierarchy

| Source | Evidence and limitation | Disposition |
| --- | --- | --- |
| [USGS 1995 mineral map](https://www.usgs.gov/media/images/mineral-map-derived-aviris-data-obtained-over-cuprite-nevada) | Mineral mapping from a different AVIRIS acquisition. Public-domain image is not a registered 1997 class raster. | Geological context only until separately registered and qualified; never resize/overlay by array shape. |
| [Kruse, Boardman and Huntington 2003](https://doi.org/10.1109/TGRS.2003.812908) ([accessible article text](https://www.researchgate.net/publication/3203214_Comparison_of_airborne_hyperspectral_data_and_eo-1_hyperion_for_mineral_mapping)) | Explicit June 19, 1997 flight identifier f970619t01p02_r02; comparison with March 2001 Hyperion. The AVIRIS-derived mineral products are not independent mineral truth for restoration of the same acquisition. No scene-03 pixel-aligned digital class raster or mapping transform verified. | Same-flight proxy/comparator candidate; not independent labels. |
| [Clark et al. 2003, Figure 10 and Table 2](https://doi.org/10.1029/2002JE001847) | Field traverse and laboratory XRD at Alunite Hill; includes mixtures, different detection sensitivities and high-resolution 1998 AVIRIS context. Field results support specimen mineralogy, not direct 1997 pixel labels. | Candidate independent sample anchors, requiring dates, coordinates, coverage and footprint verification. |
| [Swayze et al. 2014](https://pubs.usgs.gov/publication/70196084) | Regional geological interpretation and spectral mineral maps; substantial mineral mixtures and compositional variation. | Context and field-reference discovery; no pixel labels accepted. |

## Candidate public specimen anchors

The indexed USGS splib05a descriptions provide specimen identifiers, NAD27 geographic coordinates, and independent mineralogical analyses. Direct opening of these description pages was blocked in the current environment; the inventory below is provisional from indexed text, not a locally verified data file. Preserve original coordinate units and datum, rather than treating these as WGS84. Confirm collection dates, positional uncertainty, specimen representativeness, analysis detection limits and separate train/reference/label roles before use.

| Specimen and source | Native location (degrees and decimal minutes, NAD27) | Reported XRD interpretation | Candidate use only |
| --- | --- | --- | --- |
| [CU91-200A](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/kaolinite_wxl%2Bother_cu91-200a.html) | N37 31.60', W117 10.48' | Kaolinite, quartz, feldspar, trace alunite | Kaolinite presence; not alunite absence |
| [CU91-217G1](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/alunite_cu91-217g1.html) | N37 31.45', W117 12.72' | K-alunite and quartz | Alunite presence, not a pure GDS82-equivalent sample |
| [CU98-5C](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/alunite_cu98-5c.html) | N37 32.087', W117 10.193' | Alunite and opal-A dominant; minor tridymite and trace quartz | Mixed alunite-bearing specimen |
| [CU00-19A](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/kaolinite_wxl%2Bother_cu00-19a.html) | N37 32.08', W117 11.05' | Kaolinite with trace smectite and illite in clay separate | Mixed/ambiguous footprint candidate |
| [CU91-219B](https://pubs.usgs.gov/of/2003/ofr-03-395/DESCRIPT/S/dickite_cu91-219b.html) | N37 31.90', W117 13.30' | Dickite with kaolinite solid solution, quartz and calcite | Confuser/mixture, not a verified target-negative |

KGa-1 and GDS82 library spectra are candidate spectral references, not spatial labels. A specimen positive is not a pure or known-depth pixel; a non-listed mineral is not proof of absence.

## Registration blocker and acceptance procedure

[JPL flight directory](https://avng.jpl.nasa.gov/pub/ABoselli/f970619t01p02_r02c/) lists the scene-03 raster/header, flight .a.geo, scene-03 .a.nav and .a.eng. No explicit IGM/GLT or ready-to-use georeferenced scene-03 product is listed in this directory. A geometric calibration file or platform navigation record does not by itself establish a per-pixel geographic mapping. Attempts to read the header, geo, nav and reflectance README bytes failed here. No coordinate-to-pixel assignment or transform has been validated.

1. Retrieve and hash the scene/header/nav/geometry documentation and any acquisition-matched orthorectified raster, pixel lookup or independently validated registration. Record axis order, scene offsets, CRS/datum, units, spatial response/footprints and processing provenance. Confirm geometry corresponds to the exact scene-03 native raster.
2. Recover native field coordinates and dates from original records and convert NAD27 using a documented applicable datum transform, with its uncertainty. Check that samples lie inside the scene and represent stable, observable surface material; do not infer dates from specimen IDs.
3. Register using non-mineral controls (e.g. roads and terrain), not restoration or detector output. Separate fit points from independent check points. Report held-out residuals in meters and pixels, spatial distribution, bias, RMSE and maximum or 95th-percentile error. Set the allowable uncertainty before scientific evaluation based on the true footprint, positional accuracy and within-region heterogeneity. Reject ambiguous/mixed/boundary footprints or label them explicitly; do not assume nearest pixels are valid.
4. Keep independent laboratory evidence separate from image-derived map classes. Record target-specific evidence for presence, absence, confuser, mixture or unknown; absence needs an independent detection-limit/coverage argument. Do not force binary labels. Do not reuse the same specimen/replicate for fitting a detector and testing it. Keep 1995/1998 maps proxy/context until registered and validate time/footprint differences even after registration.
5. Create a versioned manifest only after qualification: acquisition/scene and source hashes; source sample/region IDs and dates; original/transformed coordinates and datum; geometry product/transform hash; held-out registration residuals; footprint coverage; mineralogical method and uncertainty; per-target class and reason; split/group, buffer, and reuse permissions. Freeze split and threshold rules on development/calibration; preserve independent acquisitions and reserved groups. No pixel-level recall/FPR or mineral recovery claim until supported independent positive and negative groups and uncertainty are available.

Current status: five catalog-described specimen candidates, one same-flight comparator publication, public geometry file listings; zero accepted pixel labels, no independently qualified absent groups or verified registration. Cube bytes, masks and product-specific calibration still require local verification before running science. No change to model, integer arithmetic or deployment gates.
