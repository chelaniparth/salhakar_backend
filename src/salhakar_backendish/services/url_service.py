"""
URL Generation Service for Central and State Acts
Generates PDF and Markdown URLs on the fly using database metadata
"""
import re
import aiohttp
from typing import Optional
from urllib.parse import quote


# Base URLs for different content types
PDF_BASE_URL = "https://storing.sfo3.digitaloceanspaces.com"
CENTRAL_ACTS_MD_BASE_URL = "https://salhakar.blr1.cdn.digitaloceanspaces.com/mds/central_acts_md"
STATE_ACTS_MD_BASE_URL = "https://salhakar.blr1.cdn.digitaloceanspaces.com/mds/state_acts_md"
SUPREME_COURT_MD_BASE_URL = "https://salhakar.blr1.cdn.digitaloceanspaces.com/mds/supreme_court_mds"


def sanitize_title_for_url(title: str) -> str:
    """
    Sanitize a title for use in URLs
    - Remove special characters like (), comma, period, colon
    - Replace spaces with underscores

    Args:
        title: The original title from the database

    Returns:
        Sanitized title safe for URL paths
    """
    if not title:
        return ""

    # Remove parentheses, commas, periods, colons, and other special chars
    sanitized = re.sub(r'[(),.:;\'"!?]', '', title)

    # Replace spaces with underscores
    sanitized = sanitized.replace(' ', '_')

    # Remove multiple consecutive underscores
    sanitized = re.sub(r'_+', '_', sanitized)

    # Remove trailing/leading underscores
    sanitized = sanitized.strip('_')

    return sanitized


def generate_central_act_pdf_url(
    year: Optional[str],
    act_number: Optional[str],
    short_title: Optional[str]
) -> Optional[str]:
    """
    Generate PDF URL for a central act

    Pattern: {BASE_URL}/central-acts/pdfs/{year}/{act_number}_{sanitized_title}.pdf

    Args:
        year: Year of the act
        act_number: Act number
        short_title: Short title of the act

    Returns:
        Full URL to the PDF file or None if required fields are missing
    """
    if not year or not act_number or not short_title:
        return None

    sanitized_title = sanitize_title_for_url(short_title)

    # Format: central-acts/pdfs/{year}/{act_number}_{sanitized_title}.pdf
    url = f"{PDF_BASE_URL}/central-acts/pdfs/{year}/{act_number}_{sanitized_title}.pdf"

    return url


def generate_state_act_pdf_url(
    state: Optional[str],
    year: Optional[str],
    act_number: Optional[str],
    short_title: Optional[str]
) -> Optional[str]:
    """
    Generate PDF URL for a state act

    Pattern: {BASE_URL}/state_acts/{state_with_underscores}/{year}/{act_number}_{sanitized_title}.pdf

    Args:
        state: State name
        year: Year of the act
        act_number: Act number
        short_title: Short title of the act

    Returns:
        Full URL to the PDF file or None if required fields are missing
    """
    if not state or not year or not act_number or not short_title:
        return None

    # Replace spaces in state name with underscores
    state_formatted = state.replace(' ', '_')
    sanitized_title = sanitize_title_for_url(short_title)

    # Format: state_acts/{state}/{year}/{act_number}_{sanitized_title}.pdf
    url = f"{PDF_BASE_URL}/state_acts/{state_formatted}/{year}/{act_number}_{sanitized_title}.pdf"

    return url


def generate_central_act_markdown_url(
    year: Optional[str],
    act_number: Optional[str],
    short_title: Optional[str]
) -> Optional[str]:
    """
    Generate Markdown URL for a central act from DigitalOcean Spaces

    Pattern: {BASE_URL}/{year}/{act_number}_{short_title}/{act_number}_{short_title}.md

    Note: The markdown files use the original title (with spaces), not sanitized

    Args:
        year: Year of the act
        act_number: Act number (will be zero-padded to 2 digits)
        short_title: Short title of the act

    Returns:
        Full URL to the markdown file or None if required fields are missing
    """
    if not year or not act_number or not short_title:
        return None

    # Zero-pad act number to 2 digits
    act_num_padded = str(act_number).zfill(2)

    # Format the folder/file name: {act_number}_{short_title}
    act_folder_name = f"{act_num_padded}_{short_title}"

    # URL encode for spaces and special characters
    # The folder structure uses actual spaces, so we need to URL encode
    url = f"{CENTRAL_ACTS_MD_BASE_URL}/{year}/{quote(act_folder_name)}/{quote(act_folder_name)}.md"

    return url


def generate_state_act_markdown_url(
    state: Optional[str],
    year: Optional[str],
    act_number: Optional[str],
    short_title: Optional[str]
) -> Optional[str]:
    """
    Generate Markdown URL for a state act from DigitalOcean Spaces

    Pattern: {BASE_URL}/{state}/{year}/{act_number}_{short_title}/{act_number}_{short_title}.md

    Note: The markdown files use the original title (with spaces), not sanitized

    Args:
        state: State name (will be URL encoded)
        year: Year of the act
        act_number: Act number (used as-is, no zero padding for state acts)
        short_title: Short title of the act

    Returns:
        Full URL to the markdown file or None if required fields are missing
    """
    if not state or not year or not act_number or not short_title:
        return None

    # Use act number as-is (no zero padding for state acts based on user's example)
    act_num = str(act_number)

    # URL encode the state name for the path
    encoded_state = quote(state)

    # Format the folder/file name: {act_number}_{short_title}
    act_folder_name = f"{act_num}_{short_title}"

    # URL encode for spaces and special characters in the title
    url = f"{STATE_ACTS_MD_BASE_URL}/{encoded_state}/{year}/{quote(act_folder_name)}/{quote(act_folder_name)}.md"

    return url


def generate_supreme_court_markdown_url(
    year: Optional[int],
    path: Optional[str],
    language: str = "english"
) -> Optional[str]:
    """
    Generate Markdown URL for a Supreme Court judgment from DigitalOcean Spaces

    Pattern: {BASE_URL}/{year}/{language}/{path}_EN/auto/{path}_EN.md

    Example: https://salhakar.blr1.cdn.digitaloceanspaces.com/mds/supreme_court_mds/1985/english/1985_1_430_431_EN/auto/1985_1_430_431_EN.md

    Args:
        year: Year of the judgment (used for folder structure)
        path: Path field from the database (e.g., "1985_1_430_431" - already includes year)
        language: Language code (default: "english")

    Returns:
        Full URL to the markdown file or None if required fields are missing
    """
    if not year or not path:
        return None

    # Construct folder/file name: {path}_EN (path already includes year)
    folder_name = f"{path}_EN"

    # URL encode the folder name for spaces and special characters
    url = f"{SUPREME_COURT_MD_BASE_URL}/{year}/{language}/{quote(folder_name)}/auto/{quote(folder_name)}.md"

    return url


async def check_url_exists(url: str) -> bool:
    """
    Check if a URL exists by making a HEAD request

    Args:
        url: The URL to check

    Returns:
        True if URL exists (status 200), False otherwise
    """
    try:
        async with aiohttp.ClientSession() as session:
            async with session.head(url, timeout=aiohttp.ClientTimeout(total=5)) as response:
                return response.status == 200
    except Exception:
        # If there's any error (timeout, connection error, etc.), assume URL doesn't exist
        return False






