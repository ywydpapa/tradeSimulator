import argparse
import os
import sys

from papertrade_store import PaperTradeStore


def reset_all_passwords(password: str = "core2020", db_path: str | None = None) -> int:
    if len(password) < 4:
        raise ValueError("비밀번호는 4자 이상이어야 합니다.")

    store = PaperTradeStore(path=db_path)
    if not store.path.exists():
        print(f"[오류] DB 파일을 찾을 수 없습니다: {store.path}")
        return 0

    with store._connection() as connection:
        table_exists = connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'paper_users'"
        ).fetchone()
        if table_exists is None:
            print(f"[오류] paper_users 테이블이 없습니다: {store.path}")
            return 0

        rows = connection.execute(
            "SELECT user_no, user_id, user_name FROM paper_users ORDER BY user_no"
        ).fetchall()
        if not rows:
            print(f"[안내] 초기화할 사용자가 없습니다: {store.path}")
            return 0

        for row in rows:
            pw_hash = PaperTradeStore._hash_password(password)
            connection.execute(
                "UPDATE paper_users SET password_hash = ? WHERE user_no = ?",
                (pw_hash, row["user_no"]),
            )
            print(
                f"초기화 완료: user_no={row['user_no']} / "
                f"user_id={row['user_id']} / user_name={row['user_name']}"
            )

    print(f"\n총 {len(rows)}명의 암호를 '{password}'(으)로 초기화했습니다. (DB: {store.path})")
    return len(rows)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="paper_users 테이블의 전체 사용자 암호를 초기화합니다."
    )
    parser.add_argument(
        "--password",
        default="core2020",
        help="설정할 기본 암호 (기본값: core2020)",
    )
    parser.add_argument(
        "--db",
        default=os.getenv("PAPER_DB_PATH"),
        help="SQLite DB 파일 경로 (미지정 시 PAPER_DB_PATH 또는 data/papertrade.sqlite3)",
    )
    args = parser.parse_args()

    try:
        reset_all_passwords(password=args.password, db_path=args.db)
        return 0
    except Exception as exc:
        print(f"[오류] 암호 초기화 실패: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
