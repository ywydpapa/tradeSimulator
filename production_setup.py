from typing import Any, Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession


MT_SETUP_QUERY = text(
    """
    SELECT activeYN, initAmt, addAmt, limitAmt, minMargin, maxMargin,
           tickRate, tickYN, lcRate, lcGap, maxCoincnt, martinYN,
           stopYN, stopAutoYN, activeVer
    FROM mtSetup
    WHERE userNo = :user_no AND attrib NOT LIKE :excluded
    LIMIT 1
    """
)
EXCLUDED_MARKETS_QUERY = text(
    """
    SELECT DISTINCT market
    FROM exCoinlist
    WHERE userNo IN (0, :user_no) AND attrib NOT LIKE :excluded
    """
)


async def read_mtpond_setup(
    session: AsyncSession,
    user_no: int,
) -> Optional[dict[str, Any]]:
    result = await session.execute(
        MT_SETUP_QUERY,
        {"user_no": user_no, "excluded": "%XXX%"},
    )
    row = result.mappings().first()
    return dict(row) if row is not None else None


async def read_excluded_markets(session: AsyncSession, user_no: int) -> set[str]:
    result = await session.execute(
        EXCLUDED_MARKETS_QUERY,
        {"user_no": user_no, "excluded": "%XXX%"},
    )
    return {
        str(row["market"]).strip()
        for row in result.mappings()
        if row.get("market")
    }
