"""Unit tests for src.cea.config."""


from src.cea.config import (
    BANK_APPS,
    BankApp,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DatabaseConfig,
    NEGATIVE_THRESHOLD,
    POSITIVE_THRESHOLD,
    PROJECT_ROOT,
    THEME_RULES,
)


class TestPaths:
    def test_project_root_exists(self) -> None:
        assert PROJECT_ROOT.exists()

    def test_data_dirs_under_root(self) -> None:
        assert DATA_RAW_DIR.relative_to(PROJECT_ROOT)
        assert DATA_PROCESSED_DIR.relative_to(PROJECT_ROOT)


class TestBankApp:
    def test_bank_apps_count(self) -> None:
        assert len(BANK_APPS) == 3

    def test_bank_app_is_frozen(self) -> None:
        b = BankApp("Test", "com.test")
        with __import__("pytest").raises(AttributeError):
            b.bank_name = "Nope"  # type: ignore[misc]

    def test_known_app_ids(self) -> None:
        ids = {a.app_id for a in BANK_APPS}
        assert "com.combanketh.mobilebanking" in ids


class TestDatabaseConfig:
    def test_defaults(self) -> None:
        cfg = DatabaseConfig()
        assert cfg.host == "localhost" or isinstance(cfg.host, str)
        assert isinstance(cfg.port, int)

    def test_url_format(self) -> None:
        cfg = DatabaseConfig()
        assert cfg.url.startswith("postgresql+psycopg2://")


class TestThresholds:
    def test_symmetric(self) -> None:
        assert POSITIVE_THRESHOLD == -NEGATIVE_THRESHOLD

    def test_theme_rules_non_empty(self) -> None:
        assert len(THEME_RULES) >= 5
        for name, patterns in THEME_RULES.items():
            assert len(patterns) > 0, f"Theme {name} has no patterns"
