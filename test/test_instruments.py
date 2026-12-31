import tempfile
from glob import glob
from os.path import basename, dirname, join

import numpy as np
import pytest
import yaml
from astropy.io import fits

from pyreduce.configuration import get_configuration_for_instrument
from pyreduce.instruments import common, instrument_info
from pyreduce.instruments.models import validate_instrument_config

supported_instruments = glob(
    join(dirname(__file__), "../pyreduce/instruments/*/config.yaml")
)
supported_instruments = [basename(dirname(f)) for f in supported_instruments]
supported_instruments = [f for f in supported_instruments if f not in ["defaults"]]


@pytest.fixture(params=supported_instruments)
def supported_instrument(request):
    return request.param


@pytest.fixture
def supported_channels(supported_instrument):
    return instrument_info.get_supported_channels(supported_instrument)


@pytest.fixture
def config(supported_instrument):
    return get_configuration_for_instrument(supported_instrument)


@pytest.mark.unit
def test_instrument_yaml_pydantic_valid(supported_instrument):
    """Validate instrument YAML files with Pydantic."""
    instrument_path = join(
        dirname(__file__), f"../pyreduce/instruments/{supported_instrument}/config.yaml"
    )
    with open(instrument_path) as f:
        instrument_data = yaml.safe_load(f)

    # This will raise ValidationError if invalid
    config = validate_instrument_config(instrument_data)
    assert config.instrument is not None


@pytest.mark.unit
def test_load_common():
    instr = instrument_info.load_instrument(None)
    assert isinstance(instr, common.Instrument)
    assert isinstance(instr, common.COMMON)


@pytest.mark.unit
@pytest.mark.parametrize("raw_mask", [True, False])
def test_load_fits_trims_only_raw_masks(tmp_path, raw_mask):
    instr = instrument_info.load_instrument(None)
    instr.info.update(
        prescan_x=1, overscan_x=2, prescan_y=2, overscan_y=1, orientation=1
    )
    pixels = np.arange(48, dtype=np.int16).reshape(6, 8)
    path = tmp_path / "frame.fits"
    fits.writeto(path, pixels)

    mask = np.zeros_like(pixels, dtype=bool)
    mask[0, 0] = True  # Outside the science region
    mask[2, 2] = True
    mask[3, 4] = True
    expected = np.rot90(mask[2:-1, 1:-2], -1).copy()
    supplied = mask if raw_mask else expected.copy()
    supplied.flags.writeable = False

    data, _ = instr.load_fits(path, "COMMON", mask=supplied)

    np.testing.assert_array_equal(data.data, np.rot90(pixels[2:-1, 1:-2], -1))
    np.testing.assert_array_equal(data.mask, expected)
    assert not np.shares_memory(data.mask, supplied)


@pytest.mark.unit
def test_load_instrument(supported_instrument):
    instr = instrument_info.load_instrument(supported_instrument)
    assert isinstance(instr, common.Instrument)


@pytest.mark.unit
def test_get_instrument_info(supported_instrument):
    info = instrument_info.get_instrument_info(supported_instrument)
    assert isinstance(info, dict)


@pytest.mark.unit
def test_channelinfo(supported_instrument, supported_channels):
    # Standard FITS header keywords
    required_keywords = ["e_instrument", "e_telescope", "e_exptime", "e_jd"]
    # PyReduce keywords
    required_keywords += [
        "e_xlo",
        "e_xhi",
        "e_ylo",
        "e_yhi",
        "e_gain",
        "e_readn",
        "e_sky",
        "e_drk",
        "e_backg",
        "e_imtype",
        "e_ctg",
        "e_ra",
        "e_dec",
        "e_obslon",
        "e_obslat",
        "e_obsalt",
    ]
    for channel in supported_channels:
        header = instrument_info.channelinfo({}, supported_instrument, channel)
        assert isinstance(header, dict)
        for key in required_keywords:
            assert key in header.keys()


@pytest.mark.unit
def test_sort_files(supported_instrument, supported_channels, config):
    for channel in supported_channels:
        files = instrument_info.sort_files(
            ".", "", "", supported_instrument, channel, **config["instrument"]
        )
        print(files)
        assert isinstance(files, list)

        # TODO Test contents of the lists
        # Maybe create debug files for each instrument and then make sure only the correct ones are in each list?
        # That would require a function for each instrument that creates the appropiate files
        # if len(files) != 0:
        # f = files[0][list(files[0].keys())[0]]
        # assert "bias" in f.keys()
        # assert "flat" in f.keys()
        # assert "wavecal" in f.keys()
        # assert "curvature" in f.keys()
        # assert "orders" in f.keys()
        # assert "science" in f.keys()


@pytest.mark.unit
def test_get_settings_fallbacks_base_class():
    """Base class returns [channel]."""
    instr = instrument_info.load_instrument(None)
    assert instr.get_settings_fallbacks("red") == ["red"]
    assert instr.get_settings_fallbacks(None) == []


@pytest.mark.unit
def test_get_settings_fallbacks_crires_plus():
    """CRIRES_PLUS returns [setting_det, setting, band]."""
    instr = instrument_info.load_instrument("CRIRES_PLUS")

    fb = instr.get_settings_fallbacks("L3340_det1")
    assert fb == ["L3340_det1", "L3340", "L"]

    fb = instr.get_settings_fallbacks("M4318_det3")
    assert fb == ["M4318_det3", "M4318", "M"]

    fb = instr.get_settings_fallbacks("J1228_det2")
    assert fb == ["J1228_det2", "J1228", "J"]


@pytest.mark.unit
def test_discover_channels_base_class():
    """Base class discover_channels returns [None]."""
    instr = instrument_info.load_instrument(None)
    channels = instr.discover_channels("/nonexistent")
    assert channels == [None]


@pytest.mark.unit
def test_discover_channels_crires_plus():
    """CRIRES_PLUS discover_channels extracts channels from file headers."""
    instr = instrument_info.load_instrument("CRIRES_PLUS")

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create mock CRIRES+ FITS files with different settings
        for wlen_id in ["J1228", "K2148"]:
            primary = fits.PrimaryHDU()
            primary.header["ESO INS WLEN ID"] = wlen_id

            hdus = [primary]
            for chip in [1, 2, 3]:
                data = np.zeros((10, 10), dtype=np.float32)
                ext = fits.ImageHDU(data, name=f"CHIP{chip}.INT1")
                hdus.append(ext)

            hdul = fits.HDUList(hdus)
            hdul.writeto(join(tmpdir, f"CRIRE.{wlen_id}.fits"))

        channels = instr.discover_channels(tmpdir)

        assert len(channels) == 6
        assert "J1228_det1" in channels
        assert "J1228_det2" in channels
        assert "J1228_det3" in channels
        assert "K2148_det1" in channels
        assert "K2148_det2" in channels
        assert "K2148_det3" in channels


@pytest.mark.unit
def test_discover_channels_empty_directory():
    """discover_channels returns [None] for empty directory."""
    instr = instrument_info.load_instrument("CRIRES_PLUS")

    with tempfile.TemporaryDirectory() as tmpdir:
        channels = instr.discover_channels(tmpdir)
        assert channels == [None]


@pytest.mark.unit
def test_validate_channel_accepts_known_and_none():
    instr = instrument_info.load_instrument("UVES")

    instr.validate_channel("MIDDLE")
    instr.validate_channel("middle")  # case-insensitive
    instr.validate_channel(None)
    instr.validate_channel("")


@pytest.mark.unit
def test_validate_channel_rejects_unknown():
    instr = instrument_info.load_instrument("UVES")

    with pytest.raises(ValueError, match="Unknown channel 'GREEN'"):
        instr.validate_channel("GREEN")


@pytest.mark.unit
def test_validate_channel_no_channel_list_accepts_all():
    """Instruments without a channels list accept any channel name."""
    instr = instrument_info.load_instrument("HERMES")

    instr.validate_channel("anything")


@pytest.mark.unit
@pytest.mark.parametrize(
    "name, channel",
    [("HARPS", "RED"), ("HARPN", "HARPN"), ("HARPSPOL", "RED"), ("UVES", "RED")],
)
def test_e_jd_is_mid_exposure_mjd(name, channel):
    """e_jd is the MJD at mid-exposure, as util.helcorr expects."""
    from astropy.time import Time

    instr = instrument_info.load_instrument(name)
    start = "2010-04-01T03:00:00"
    header = fits.Header()
    for key in ("DATE-OBS", "DATE"):
        header[key] = start
    header["MJD-OBS"] = Time(start).mjd
    header["EXPTIME"] = 600.0
    header["RA"] = 150.0
    header["DEC"] = -20.0

    out = instr.add_header_info(header, channel)

    assert out["e_jd"] == pytest.approx(Time(start).mjd + 300 / 86400, abs=1e-8)
