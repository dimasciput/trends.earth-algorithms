import ee
from ee.ee_exception import EEException
from te_schemas.schemas import BandInfo

from .util import TEImage

LAND_COVER_INITIAL_YEAR = 1992
LAND_COVER_FINAL_YEAR = 2022


def _select_lc(lc, year, logger, fake_data=False):
    try:
        image = lc.select(f"y{year}")
        image.getInfo()
    except EEException:
        if year < LAND_COVER_INITIAL_YEAR and fake_data:
            image = lc.select(f"y{LAND_COVER_INITIAL_YEAR}")
            logger.warning(
                f"Could not select year {year} from land cover asset. Returning data from {LAND_COVER_INITIAL_YEAR}."
            )
        elif year > LAND_COVER_FINAL_YEAR and fake_data:
            image = lc.select(f"y{LAND_COVER_FINAL_YEAR}")
            logger.warning(
                f"Could not select year {year} from land cover asset. Returning data from {LAND_COVER_FINAL_YEAR}."
            )
    return image


LC_SOURCE_DEFAULT_NODATA = 255


def _load_lc_source_image(asset):
    """Load the land cover source image.

    ``asset`` is either an Earth Engine asset id, or a ``gs://`` URI of a Cloud
    Optimized GeoTIFF in Google Cloud Storage, which is read directly (no asset
    needs to be created or shared).
    """
    if asset.startswith("gs://"):
        return ee.Image.loadGeoTIFF(asset)
    return ee.Image(asset)


def _select_lc_source(lc, year, lc_source):
    """Select one year from a land cover source asset.

    ``lc_source`` is a dict with ``band_template`` (e.g. ``"classification_{year}"``)
    and ``available_years``. Unlike the ESA CCI asset, years are not assumed to be
    contiguous, so a missing year is an error (no fallback to a neighbouring year).
    """
    if year not in lc_source["available_years"]:
        raise ValueError(
            f"Year {year} is not available in land cover source "
            f"{lc_source['asset']}. Available years: "
            f"{sorted(lc_source['available_years'])}"
        )
    return lc.select(lc_source["band_template"].format(year=year))


def land_cover(
    year_initial,
    year_final,
    trans_matrix,
    esa_to_custom_nesting,  # defines how ESA nests to custom classes
    ipcc_nesting,  # defines how custom classes nest to IPCC
    additional_years,  # allows including years of lc outside of period
    logger,
    annual_lc=False,
    fake_data=False,  # return data from closest available year if year is outside of range
    lc_source=None,  # optional alternative land cover asset (see below)
):
    """
    Calculate land cover indicator.

    By default the ESA CCI land cover asset is used. If ``lc_source`` is given
    it replaces ESA CCI. It is a dict with:

    * ``asset``: GEE image asset id (one band per year),
    * ``band_template``: band name per year, e.g. ``"classification_{year}"``,
    * ``available_years``: years present in the asset,
    * ``nesting``: ``LCLegendNesting`` from the source classes to the custom
      legend (used in place of ``esa_to_custom_nesting``),
    * ``nodata`` (optional): nodata class value, default 255.
    """
    logger.debug("Entering land_cover function.")

    # Land cover
    if lc_source is None:
        lc = ee.Image("users/geflanddegradation/toolbox_datasets/lcov_esacc_1992_2022")
        lc = lc.where(lc.eq(9999), -32768)
        lc = lc.updateMask(lc.neq(-32768))

        def select_lc(year):
            return _select_lc(lc, year, logger)

        def year_in_range(year):
            return LAND_COVER_INITIAL_YEAR <= year <= LAND_COVER_FINAL_YEAR

        range_desc = f"{LAND_COVER_INITIAL_YEAR}-{LAND_COVER_FINAL_YEAR}"
    else:
        logger.info(f"Using land cover source {lc_source['asset']}")
        lc = _load_lc_source_image(lc_source["asset"])
        lc = lc.updateMask(lc.neq(lc_source.get("nodata", LC_SOURCE_DEFAULT_NODATA)))
        esa_to_custom_nesting = lc_source["nesting"]

        def select_lc(year):
            return _select_lc_source(lc, year, lc_source)

        def year_in_range(year):
            return year in lc_source["available_years"]

        range_desc = str(sorted(lc_source["available_years"]))

    lc_initial = select_lc(year_initial)
    lc_final = select_lc(year_final)

    # Transition codes are based on the class code indices (i.e. their order when
    # sorted by class code) - not the class codes themselves. So need to reclass
    # the land cover used for the transition calculations from the raw class codes
    # to the positional indices of those class codes. And before doing that, need to
    # reclassified initial and final layers to the IPCC (or custom) classes.
    class_codes = sorted([c.code for c in esa_to_custom_nesting.parent.key])
    class_positions = [*range(1, len(class_codes) + 1)]
    lc_bl = lc_initial.remap(
        esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
    ).remap(class_codes, class_positions)
    lc_tg = lc_final.remap(
        esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
    ).remap(class_codes, class_positions)

    # compute transition map (first digit for baseline land cover, and second
    # digit for target year land cover)
    lc_tr = lc_bl.multiply(esa_to_custom_nesting.parent.get_multiplier()).add(lc_tg)

    # definition of land cover transitions as degradation (-1), improvement
    # (1), or no relevant change (0)
    lc_dg = lc_tr.remap(trans_matrix.get_list()[0], trans_matrix.get_list()[1]).rename(
        "Land_cover_degradation"
    )

    # Remap persistence classes so they are sequential. This
    # makes it easier to assign a clear color ramp in QGIS.
    lc_tr = lc_tr.remap(
        trans_matrix.get_persistence_list()[0], trans_matrix.get_persistence_list()[1]
    ).rename(f"Land_cover_transitions_{year_initial}-{year_final}")

    logger.debug("Setting up output.")
    lc_baseline_esa = lc_initial.rename(f"Land_cover_{year_initial}")
    lc_target_esa = lc_final.rename(f"Land_cover_{year_final}")
    out = TEImage(
        lc_dg.addBands(lc_baseline_esa).addBands(lc_target_esa).addBands(lc_tr),
        [
            BandInfo(
                "Land cover (degradation)",
                add_to_map=True,
                metadata={
                    "year_initial": year_initial,
                    "year_final": year_final,
                    "trans_matrix": trans_matrix.dumps(),
                    "nesting": ipcc_nesting.dumps(),
                },
            ),
            BandInfo(
                "Land cover (ESA classes)",
                metadata={
                    "year": year_initial,
                    "nesting": esa_to_custom_nesting.dumps(),
                },
            ),
            BandInfo(
                "Land cover (ESA classes)",
                metadata={"year": year_final, "nesting": esa_to_custom_nesting.dumps()},
            ),
            BandInfo(
                "Land cover transitions",
                add_to_map=True,
                metadata={
                    "year_initial": year_initial,
                    "year_final": year_final,
                    "nesting": ipcc_nesting.dumps(),
                },
            ),
        ],
    )

    filtered_years = []
    for year in additional_years:
        if year == year_initial or year == year_final:
            logger.warning(
                f"Year {year} is already included as initial or final year. Skipping."
            )
        elif not year_in_range(year):
            if fake_data and lc_source is None:
                filtered_years.append(year)
                logger.warning(
                    f"Year {year} is outside of available land cover data range "
                    f"({range_desc}) "
                    "Including it anyway because fake_data=True."
                )
            else:
                logger.warning(
                    f"Year {year} is outside of available land cover data range. Skipping."
                )
        else:
            filtered_years.append(year)
    additional_years = filtered_years

    if annual_lc:
        years = [*range(year_initial, year_final + 1)] + additional_years
    else:
        years = [year_initial, year_final] + additional_years
    logger.debug(f"Adding lc layers for {years}")
    years = list(set(years))
    lc_remapped = select_lc(years[0]).remap(
        esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
    )
    d_lc = [
        BandInfo(
            "Land cover",
            add_to_map=True,  # because this is initial year
            metadata={"year": years[0], "nesting": ipcc_nesting.dumps()},
        )
    ]
    for year in years[1:]:
        lc_remapped = lc_remapped.addBands(
            select_lc(year).remap(
                esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
            )
        )
        if year == year_final:
            add_to_map = True
        else:
            add_to_map = False
        d_lc.append(
            BandInfo(
                "Land cover",
                add_to_map=add_to_map,
                metadata={"year": year, "nesting": ipcc_nesting.dumps()},
            )
        )
    lc_remapped = lc_remapped.rename([f"Land_cover_{year}" for year in years])
    out.addBands(lc_remapped, d_lc)

    out.image = out.image.unmask(-32768).int16()

    logger.debug("Leaving land_cover function.")

    return out


def land_cover_deg(
    year_initial,
    year_final,
    trans_matrix,
    esa_to_custom_nesting,  # defines how ESA nests to custom classes
    ipcc_nesting,  # defines how custom classes nest to IPCC
    logger,
    fake_data=False,  # return data from closest available year if year is outside of range
):
    """
    Calculate land cover indicator.
    """
    logger.debug("Entering land_cover function.")

    # Land cover
    lc = ee.Image("users/geflanddegradation/toolbox_datasets/lcov_esacc_1992_2022")
    lc = lc.where(lc.eq(9999), -32768)
    lc = lc.updateMask(lc.neq(-32768))

    lc_initial = _select_lc(lc, year_initial, logger)
    lc_final = _select_lc(lc, year_final, logger)

    # Transition codes are based on the class code indices (i.e. their order when
    # sorted by class code) - not the class codes themselves. So need to reclass
    # the land cover used for the transition calculations from the raw class codes
    # to the positional indices of those class codes. And before doing that, need to
    # reclassified initial and final layers to the IPCC (or custom) classes.
    class_codes = sorted([c.code for c in esa_to_custom_nesting.parent.key])
    class_positions = [*range(1, len(class_codes) + 1)]
    lc_bl = lc_initial.remap(
        esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
    ).remap(class_codes, class_positions)
    lc_tg = lc_final.remap(
        esa_to_custom_nesting.get_list()[0], esa_to_custom_nesting.get_list()[1]
    ).remap(class_codes, class_positions)

    # compute transition map (first digit for baseline land cover, and second
    # digit for target year land cover)
    lc_tr = lc_bl.multiply(esa_to_custom_nesting.parent.get_multiplier()).add(lc_tg)

    # definition of land cover transitions as degradation (-1), improvement
    # (1), or no relevant change (0)
    lc_dg = lc_tr.remap(trans_matrix.get_list()[0], trans_matrix.get_list()[1]).rename(
        "Land_cover_degradation"
    )

    logger.debug("Leaving land_cover_deg function.")
    return lc_dg.unmask(-32768).int16()
