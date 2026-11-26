"""The forbidden-field guard (pixelmedia.privacy): what it refuses, what it
must let through, and the shapes of data it reads.

The field lists are the real ones of the layers the Media fetchers query
(layer metadata read on 2026-11-24), so a pattern that starts refusing a
physical attribute those fetchers need fails here, not in a fetch."""

import pytest

from pixelmedia import opa, privacy
from pixelmedia.privacy import FORBIDDEN_PATTERNS, assert_no_pii, forbidden

# What pixelmedia.opa refused before the list moved here: nothing may fall off
OPA_ORIGINAL = ["owner_1", "owner_2", "mailing_street", "mailing_address_1", "sale_price", "sale_date",
                "taxable_land", "exempt_building", "market_value", "homestead_exemption", "exterior_condition",
                "book_and_page", "registry_number", "cross_reference", "recording_date", "OWNER_1"]

# Delaware County parcel and zoning layers: staff usernames, the folio
# number, the site address, the link to the owner's record, the free-text
# legal descriptions, the tax year
COUNTY = ["CREATEDBY", "MODIFIEDBY", "created_user", "last_edited_user", "Creator", "Editor", "PARID", "ADRCAT",
          "CLICKTHROU", "LEGAL2", "LEGAL3", "TAXYR", "TaxDistrictName", "OWNER", "Applicant",
          # ... and the two user-name fields as PASDA's copy of the zoning layer spells them (a shapefile's
          # field names stop at ten characters)
          "created_us", "last_edite"]

# USACE National Structure Inventory: dollar values and people
NSI = ["val_struct", "val_cont", "val_vehic", "fullrep", "depindex", "pop2amu65", "pop2amo65", "pop2pmu65",
       "pop2pmo65", "students", "o65disable", "u65disable", "creprcnt", "crerank", "novehprob", "vehperunit",
       # people per structure as estimated by ORNL (in the NSI's documentation; not yet in its replies)
       "ornl_med", "ornl_low", "ornl_hgh"]

# FEMA/ORNL USA Structures: the property address and people per building
USA_STRUCTURES = ["PROP_ADDR", "PROP_CITY", "PROP_ZIP", "POP_MEDIAN", "POP_CI95_UPPER", "POP_CI95_LOWER"]

# What any assessment table might call the same things
GENERIC = ["OWNER1", "OWNERNAME", "owner_name", "co_owner", "MAILADDR", "MAIL_CITY", "mailing_zip", "SALEPRICE",
           "SALE_DATE", "last_sale_price", "TAX_ID", "taxes", "ASSESSMENT", "assessed_value", "TOTALVALUE",
           "land_value", "DEEDBOOK", "grantor", "grantee", "phone", "contact_email", "created_by", "modified_by",
           "updated_by"]


@pytest.mark.parametrize("name", OPA_ORIGINAL + COUNTY + NSI + USA_STRUCTURES + GENERIC)
def test_personal_money_and_address_fields_are_forbidden(name):
    assert forbidden([name]) == [name]
    assert forbidden([name.upper()]) == [name.upper()] and forbidden([name.lower()]) == [name.lower()]


# Field lists the fetchers do ask for or receive, by layer
HARMLESS = {
    "DVRPC impervious 2015 (building outlines)": ["objectid", "class", "height_std", "height_estimate",
                                                  "Shape__Area", "Shape__Length"],
    "DVRPC land use 2023": ["objectid", "lu23cat", "lu23catn", "lu23sub", "lu23subn", "lu23dev", "mixeduse",
                            "state_name", "co_name", "mun_name", "geoid", "acres"],
    "Delaware County zoning (the county's server)": ["Zoning_Dist", "MUNI_NAME", "Legend_Info", "LABEL",
                                                     "OVERALL_CATEGORY", "Zoning_Code", "Group_Category", "Source",
                                                     "created_date", "last_edited_date"],
    # every field of PASDA's layer except its two user-name fields
    "Delaware County zoning (PASDA's copy)": ["OBJECTID_1", "Shape", "OBJECTID", "Zoning_Dis", "NO", "MUNI_NAME",
                                              "Legend_Inf", "LABEL", "OVERALL_CA", "Zoning_Cod", "QA_Municip",
                                              "Group_Cate", "Source", "created_da", "last_edi_1", "Shape__Are",
                                              "Shape__Len", "Shape_Length", "Shape_Area"],
    "NSI physical fields": ["fd_id", "bid", "occtype", "st_damcat", "bldgtype", "found_type", "found_ht",
                            "num_story", "sqft", "bldheight", "ftprntid", "ftprntsrc", "ftprntsqft", "usastrucid",
                            "source", "med_yr_blt", "resunits", "cbfips", "ground_elv", "grnd_elv_m", "x", "y"],
    "USA Structures physical fields": ["BUILD_ID", "OCC_CLS", "PRIM_OCC", "SEC_OCC", "OUTBLDG", "HEIGHT", "SQMETERS",
                                       "SOURCE", "IMAGE_DATE", "PROD_DATE", "VAL_METHOD", "B_CODE", "UUID"],
    "PAD-US (all fields)": ["Access_Dt", "Access_Src", "Agg_Src", "Category", "Comments", "Date_Est", "Des_Tp",
                            "EHoldTyp", "EsmtHldr", "FeatClass", "GAPCdDt", "GAPCdSrc", "GAP_Sts", "GIS_Acres",
                            "GIS_Src", "IUCNCtDt", "IUCNCtSrc", "IUCN_Cat", "Loc_Ds", "Loc_Mang", "Loc_Nm", "Loc_Own",
                            "Mang_Name", "Mang_Type", "OBJECTID", "Own_Name", "Own_Type", "Pub_Access",
                            "Shape__Area", "Shape__Length", "Source_PAID", "Src_Date", "State_Nm", "TranspPct",
                            "Unit_Nm", "WDPA_Cd", "WebServiceMangName"],
    "NHD area (all fields)": ["AREASQKM", "ELEVATION", "FCODE", "FDATE", "FTYPE", "GLOBALID", "GNIS_ID", "GNIS_NAME",
                              "OBJECTID", "PERMANENT_IDENTIFIER", "RESOLUTION", "SHAPE_Area", "SHAPE_Length",
                              "VISIBILITYFILTER"],
    "NWI wetlands (all fields)": ["ACRES", "ATTRIBUTE", "GlobalID", "OBJECTID", "QAQC_CODE", "Shape_Area",
                                  "Shape_Length", "WETLAND_TYPE"],
    "TIGERweb places (the boundary)": ["AREALAND", "AREAWATER", "BASENAME", "CBSAPCI", "CENTLAT", "CENTLON",
                                       "DISP_CLR", "FUNCSTAT", "GEOID", "INTPTLAT", "INTPTLON", "LSADC", "MTFCC",
                                       "NAME", "NECTAPCI", "OBJECTID", "OID", "PLACE", "PLACECC", "PLACENS", "STATE"],
    "PEMA imagery tile index": ["OBJECTID_1", "Shape", "TILEID", "TIFF_URL", "SID_URL", "JP2_URL", "Nav_Source",
                                "Shape_Leng", "OBJECTID", "Shape_Le_1", "Shape_Length", "Shape_Area"],
    "Philadelphia footprints and OPA": ["objectid", "approx_hgt", "max_hgt", "address", "parcel_id_num",
                                        *opa.OPA_COLUMNS, *opa.PWD_COLUMNS],
}


@pytest.mark.parametrize("layer", sorted(HARMLESS))
def test_physical_attributes_pass(layer):
    assert forbidden(HARMLESS[layer]) == []
    assert_no_pii([{"type": "Feature", "geometry": None, "properties": dict.fromkeys(HARMLESS[layer])}])


def test_validation_method_is_not_a_dollar_value():
    # "val_*" is how the NSI names its dollar fields; USA Structures'
    # VAL_METHOD ("Automated", "Unverified") is the documented exception
    assert forbidden(["VAL_METHOD", "val_struct", "Val_Method"]) == ["val_struct"]
    assert "val_method" in privacy.ALLOWED and all(a == a.lower() for a in privacy.ALLOWED)


def test_editor_names_are_caught_in_their_shapefile_spelling_and_edit_dates_are_not():
    # ArcGIS editor tracking keeps four fields: who created a row and when,
    # who edited it last and when. The user names are forbidden; the dates
    # are harmless. A shapefile cuts all four to ten characters, and the
    # server then tells the second pair apart by a suffix: last_edite is the
    # user, last_edi_1 the date (PASDA's zoning layer, read Nov. 24, 2026)
    assert forbidden(["created_user", "created_date", "last_edited_user", "last_edited_date"]) == [
        "created_user", "last_edited_user"]
    assert forbidden(["created_us", "created_da", "last_edite", "last_edi_1"]) == ["created_us", "last_edite"]
    assert forbidden(["CREATED_US", "Last_Edite", "LAST_EDITED_DATE", "zoning.last_edite"]) == [
        "CREATED_US", "Last_Edite", "zoning.last_edite"]
    # "last_edite*" would take the date with the user; the date's full name is the listed exception
    assert "last_edited_date" in privacy.ALLOWED and "last_edite*" in FORBIDDEN_PATTERNS
    assert_no_pii([{"type": "Feature", "geometry": None, "properties": {"LABEL": "ROA", "last_edited_date": 1}}])
    with pytest.raises(ValueError, match="last_edite"):
        assert_no_pii([{"type": "Feature", "geometry": None, "properties": {"LABEL": "ROA", "last_edite": "jdoe"}}])


def test_population_estimates_are_forbidden_under_every_name_the_sources_use():
    # NSI pop2amu65..., USA Structures POP_MEDIAN..., and ornl_med, ornl_low,
    # ornl_hgh, the ORNL estimate the NSI's documentation adds per structure
    assert forbidden(["ornl_med", "ORNL_LOW", "ornl_hgh", "pop2amu65", "POP_MEDIAN", "sqft", "usastrucid"]) == [
        "ornl_med", "ORNL_LOW", "ornl_hgh", "pop2amu65", "POP_MEDIAN"]


def test_forbidden_keeps_order_spelling_and_reports_each_name_once():
    assert forbidden(["height", "OWNER1", "class", "Sale_Price", "OWNER1"]) == ["OWNER1", "Sale_Price"]
    assert forbidden([]) == []


def test_table_qualified_names_are_matched_on_the_field_part():
    # Joined ArcGIS layers return "table.field"
    assert forbidden(["parcels.OWNER1", "gis.dbo.assess.TAXYR", "gis.dbo.bldg.HEIGHT", "structures.VAL_METHOD"]) == [
        "parcels.OWNER1", "gis.dbo.assess.TAXYR"]


def _feature(**props):
    return {"type": "Feature", "geometry": None, "properties": props}


def test_assert_no_pii_reads_every_shape_it_is_given():
    clean, dirty = _feature(height=10), _feature(height=10, owner1="SMITH JOHN")
    for ok in ({"type": "FeatureCollection", "features": [clean]}, [clean], {"rows": [{"parcelid": 1}]},
               [{"parcelid": 1}], [{"attributes": {"OBJECTID": 1}, "geometry": {}}], clean,
               {"type": "FeatureCollection", "features": []}, [], [{"type": "Feature", "properties": None}]):
        assert_no_pii(ok)
    for bad in ({"type": "FeatureCollection", "features": [dirty]}, [dirty], {"rows": [{"mailing_zip": "19063"}]},
                [{"SALEPRICE": 1}], [{"attributes": {"OWNER": "X"}, "geometry": {}}], dirty):
        with pytest.raises(ValueError, match="forbidden"):
            assert_no_pii(bad)


def test_every_feature_is_checked_not_just_the_first():
    # GeoJSON features need not share one set of properties
    data = {"type": "FeatureCollection", "features": [_feature(a=1)] * 50 + [_feature(a=1, val_struct=250000.0)]}
    with pytest.raises(ValueError, match="val_struct"):
        assert_no_pii(data)


def test_a_misshaped_argument_is_an_error_not_a_pass():
    # {"owner": ...} is neither a collection nor rows: silently checking
    # nothing would report it clean
    with pytest.raises(TypeError):
        assert_no_pii({"something": "else"})
    with pytest.raises(TypeError):
        assert_no_pii(["not a feature"])


def test_opa_keeps_its_names_and_shares_the_list():
    assert opa.FORBIDDEN_PATTERNS is FORBIDDEN_PATTERNS and opa.assert_no_pii is assert_no_pii
    opa.check_columns(opa.OPA_COLUMNS)
    with pytest.raises(ValueError, match="forbidden"):
        opa.check_columns(["parcel_number", "owner_1"])


def test_patterns_are_lower_case_and_unique():
    assert all(p == p.lower() for p in FORBIDDEN_PATTERNS)
    assert len(set(FORBIDDEN_PATTERNS)) == len(FORBIDDEN_PATTERNS)
