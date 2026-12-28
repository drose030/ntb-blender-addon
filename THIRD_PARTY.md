# Third-party data and images

Every data file the add-on ships, where it comes from and under which terms. The Python code is NTB's own. The paths are
those in the installed add-on; in its source repository they lie below `addon/`.

## assets/climate/koppen_0p5.bin

Koeppen-Geiger climate classes at 0.5 degrees. Beck, H.E., McVicar, T.R., Vergopolan, N., Berg, A., Lutsko, N.J., Dufour, A.,
Zeng, Z., Jiang, X., van Dijk, A.I.J.M. and Miralles, D.G. (2023): High-resolution (1 km) Koeppen-Geiger maps for 1901-2099
based on constrained CMIP6 projections, Scientific Data 10, 724, https://doi.org/10.1038/s41597-023-02549-6; map for
1991-2020 from https://doi.org/10.6084/m9.figshare.21789074.
Licence: CC BY 4.0, https://creativecommons.org/licenses/by/4.0/.
Changes: the cells were copied as bytes and compressed; cells without a class within 1.5 degrees of land took the nearest
land cell's class.

## assets/vegetation/far_trees.png

Rows of trees cut from NTB's own tree atlas. Broadleaf trees and shrubs were drawn procedurally by NTB; the conifers are
renders of the model "fir_tree_01" from Poly Haven (https://polyhaven.com/a/fir_tree_01, CC0 1.0).

## assets/vegetation/far_ground_*.png

Reduced and processed copies of CC0 1.0 textures (https://creativecommons.org/publicdomain/zero/1.0/):

| File | Source |
| --- | --- |
| far_ground_grass.png, far_ground_grass_normal.png | ambientCG Grass004, https://ambientcg.com/view?id=Grass004 |
| far_ground_grass_dry.png | ambientCG Grass003, https://ambientcg.com/view?id=Grass003 |
| far_ground_wild_grass.png | ambientCG Grass002, https://ambientcg.com/view?id=Grass002 |
| far_ground_bare.png | Poly Haven brown_mud_dry, https://polyhaven.com/a/brown_mud_dry |

## config/tree_species_by_country.json

Shares of tree genera per country and climate zone, compiled by NTB. Only figures were taken from the publications below,
no text, pictures or data files. "facts only" means that the publisher states no licence that was relied on. The links are in
the file's `sources`.

| Publisher | Publication | Terms as recorded |
| --- | --- | --- |
| BMLEH / Thuenen-Institut | Der Wald in Deutschland: ausgewaehlte Ergebnisse der vierten Bundeswaldinventur | facts only, not reproduced (no licence stated) |
| Senatsverwaltung fuer Mobilitaet, Verkehr, Klimaschutz und Umwelt Berlin | Strassenbaeume in Berlin, Bestand nach Gattungen (Bericht Nr. 75) | facts only, not reproduced (no licence stated) |
| BMLUK | Oesterreichischer Waldbericht 2023 (Oesterreichische Waldinventur 2016/21) | facts only, not reproduced (no licence stated) |
| Stadt Wien / Wiener Stadtgaerten | Strassenbaeume nach Baumgattungen und Altersgruppen 2023 (OGD table) | facts only, not reproduced (no licence stated) |
| waldwissen.net (WSL / BAFU report) | Waldbericht Schweiz 2025 (LFI5 interim results 2018-2022), summary | facts only, not reproduced (no licence stated) |
| SWILD / Gruen Stadt Zuerich | Biodiversitaetsindex 2021 fuer Stadtbaeume im Klimawandel, Table A1 | facts only, not reproduced (no licence stated) |
| Wageningen Environmental Research | Zevende Nederlandse Bosinventarisatie (WOt-rapport 142), Table 6.1 | facts only, not reproduced (no licence stated) |
| Natuur & Milieu | Bomen voor biodiversiteit, annex 3 (28 municipalities) | facts only, not reproduced (no licence stated) |
| IGN | Memento 2024 (inventaire forestier national), principaux chiffres sur les essences | non-commercial reproduction only; facts only, not reproduced |
| Ville de Paris | Les arbres (Paris open data), domanialite Alignement | ODbL 1.0 |
| SPW Wallonie | L'environnement wallon en 10 infographies: Forets | facts only, not reproduced (no licence stated) |
| opendata.brussels.be | Arbres geres par la Ville de Bruxelles, Bruxelles Environnement et Bruxelles Mobilite | CC BY 4.0 |
| Administration de la nature et des forets, Luxembourg | Chiffres cles de la foret luxembourgeoise, IFN 3e cycle (situation 2023) | facts only, not reproduced (no licence stated) |
| Ville de Luxembourg | Les arbres dans la ville (brochure; cadastre of January 2023) | facts only, not reproduced (no licence stated) |
| Springer (Gasparini et al.) | Italian National Forest Inventory, Methods and Results of the Third Survey, chapter 7, Table 7.7 (INFC2015) | CC BY 4.0 |
| Comune di Bologna | Alberi in manutenzione (trees in paved pits, field dimora Formella) | CC BY 4.0 |
| Forest Research (GB) | Forestry Statistics 2025, chapter 1, tables 1.8c and 1.9c | Crown copyright; facts only, not reproduced |
| Treeconomics | Islington Public Tree Inventory, i-Tree Eco Inventory Report | facts only, not reproduced (no licence stated) |
| DAFM (copy at the European Forest Data Centre) | Ireland's National Forest Inventory 2017 - Results, table 4.2.1 | facts only, not reproduced (no licence stated) |
| Dublin City Council | Tree DCC (total tree population CSV) | CC BY |
| MITECO | Anuario de Estadistica Forestal 2017, Estructura forestal, tables 2.6 and 2.7 | facts only, not reproduced (no licence stated) |
| Ayuntamiento de Madrid | Analisis del arbolado viario, Ciudad de Madrid | facts only, not reproduced (no licence stated) |
| ICNF | 6.o Inventario Florestal Nacional, Relatorio Final (IFN6), table 106.PTC | facts only, not reproduced (no licence stated) |
| Camara Municipal de Lisboa | Arvoredo (LOCAL = Via publica) | CC0 1.0 |
| USDA Forest Service | Forest Resources of the United States, 2017 (WO-GTR-97), tables 21 and 22 | US federal work, public domain |
| NYC Parks / NYC Open Data | 2015 Street Tree Census - Tree Data | public access (no licence named) |
| FOREST EUROPE | State of Europe's Forests 2020, figure 1.2-2 | facts only, not reproduced (no licence stated) |
| Li et al., arXiv:2602.19123 | StreetTree: a large-scale global benchmark for fine-grained tree species classification | CC BY 4.0 |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Sweden | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Finland | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Norway | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Russian Federation | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Canada | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): China | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Japan | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Republic of Korea | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Indonesia | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): India | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Turkey | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Chile | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): Colombia | facts only, not reproduced (country-submitted report, no licence stated) |
| FAO / national correspondent | FAO, Global Forest Resources Assessment 2020, country report, table 2b (growing stock composition): South Africa | facts only, not reproduced (country-submitted report, no licence stated) |
| ABARES (Commonwealth of Australia) | Australia's forests at a glance 2019, with data to 2017-18: Australia's forest area by forest type (eucalypt 101,058, acacia 10,813, melaleuca 6,382 of 131,615 thousand ha native forest) | CC BY 4.0 (the imprint page of the PDF; DOI 10.25814/5dc8d577976b8) |
| City of Helsinki / HRI | Helsingin kaupungin puurekisteri (Helsinki tree register, WFS Puurekisteri_piste, paatyyppi Katu) | CC BY 4.0 |
| City of Edmonton | Trees (City of Edmonton open data, location_type Boulevard) | City of Edmonton Open Data Terms of Use v2.1 (worldwide, royalty-free, commercial use allowed) |
| City of Vancouver | Public trees (City of Vancouver open data) | Open Government Licence - Vancouver |
| San Francisco Public Works / DataSF | San Francisco Street Tree Inventory (legalstatus DPW Maintained) | ODC Public Domain Dedication and Licence (PDDL 1.0) |
| City and County of Denver | Tree Inventory Denver (site designations Street Tree and Private Maintained Street Tree) | Public Domain (as stated by the portal) |
| Gobierno de la Ciudad de Buenos Aires | Arbolado Publico Lineal 2017-2018 (CSV, 370,180 street trees) | CC BY 2.5 AR |
| Zenodo 13893349 | Nairobi street trees, field data of 12 neighbourhoods (Gerow et al.) | CC BY 4.0 |
| Zenodo 12565357 / Dryad | Data from: The abundance and distributional (in)equalities of forageable street tree resources in Lagos Metropolis (Adeyemi and Shackleton) | CC0 1.0 |
| NILIM, MLIT (Japan) | Waga kuni no gairoju XII (road greening tree survey, 31 March 2022), national totals of street trees (high trees) | facts only, not reproduced (no licence stated) |
| City of Melbourne | Trees, with species and dimensions (Urban Forest), located_in Street | CC BY 4.0 |
| USDA Forest Service, Forest Inventory and Analysis Program | FIA EVALIDator, Florida evaluation group 122023: aboveground biomass of live trees (>=1 in d.b.h./d.r.c.) on forest land by species, summed to genus (3,062 plots) | US federal government work (no copyright, 17 USC 105); the FIA pages state no separate licence text - facts only |
| City of Miami Beach Public Works GIS | Miami Beach Tree Inventory (gc_TreeInventory MapServer layer 0, 56,448 records, GPS dates 2013-2022) | no licence stated (ArcGIS item 639732e2bf4043c7898dd7fbf495d08f has empty licenseInfo, public access) - facts only |
| City of New Orleans open data (Parks and Parkways / GIS) | Tree Location (3tyj-9x33, 106,820 points, updated 2025-04-17) | no licence stated (Socrata licence field empty) - facts only |
| City of Austin open data portal | Tree Inventory (wrik-xasw, 62,274 points, as of 2020-03-13) | Public Domain (Socrata licenseId PUBLIC_DOMAIN) |
| Ajuntament de Barcelona, Open Data BCN | Arbrat viari (street trees ARBRE VIARI + PALMERA VIARI, CSV) | CC BY 4.0 (CKAN license_title: Creative Commons Attribution 4.0) |
| Ajuntament de Valencia (Open Data VLCi) | Arbratge / Arbolado (ArcGIS layer MedioAmbiente/151, 161,761 trees, tipo_situacion per tree) | CC BY 4.0 (CKAN: Atribucion 4.0 Internacional) |
| MITECO (Banco de Datos de la Naturaleza) | Tercer Inventario Forestal Nacional 1997-2007, Canarias (chapter text, Tables 2 and 3: area by species of monte arbolado, IFN2 and IFN3) | no licence stated (facts only, not reproduced) |

The species names keyed on Wikidata items come from Wikidata (CC0 1.0).

## File formats

No code of others is included. The layouts of some game files were learned from public sources: the CSP tree model
format from Content Manager's converter (gro-ove/actools, MS-PL), the AI line format from public parsers (actools,
AssettoServer).

## Licence texts the export writes into a track

- `licences/LICENSE-EZ-TREE.txt` and `licences/LICENSE-THREE.txt`: the MIT licences of EZ-Tree, with which NTB
  grew the 3D tree models of a track, and of three.js, which EZ-Tree uses. Neither program is part of this repository.
- `licences/DINOv3-LICENSE.md`: the licence of the model behind the canopy
  data some tracks were built with. Neither the model nor its data are part of this repository.

## LICENSE

The GNU General Public License, version 3, (C) Free Software Foundation, copied verbatim.
