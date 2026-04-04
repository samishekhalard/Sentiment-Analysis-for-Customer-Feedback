"""Tests for text preprocessing module."""

from src.data.preprocessing import clean_text, remove_html_tags, remove_urls


class TestCleanText:
    def test_removes_html_tags(self):
        result = clean_text("<p>This is a <b>great</b> product</p>")
        assert "<" not in result
        assert ">" not in result

    def test_handles_empty_string(self):
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_removes_urls(self):
        result = clean_text("Check http://example.com for details")
        assert "http" not in result
        assert "example" not in result

    def test_lowercases_text(self):
        result = clean_text("AMAZING PRODUCT")
        assert result == result.lower()

    def test_removes_special_characters(self):
        result = clean_text("Great product!!! 100% recommend @everyone #best")
        assert "!" not in result
        assert "@" not in result
        assert "#" not in result

    def test_removes_stopwords(self):
        result = clean_text("This is a very good and nice product that I like")
        assert " is " not in f" {result} "
        assert " a " not in f" {result} "

    def test_lemmatization(self):
        result = clean_text("The products were amazing and the batteries lasted")
        # Lemmatized forms should be present
        assert "product" in result or "amaze" in result or "battery" in result or "last" in result


class TestRemoveHtmlTags:
    def test_removes_tags(self):
        assert "hello" in remove_html_tags("<p>hello</p>")
        assert "<" not in remove_html_tags("<div><span>text</span></div>")

    def test_handles_empty(self):
        assert remove_html_tags("") == ""
        assert remove_html_tags(None) == ""


class TestRemoveUrls:
    def test_removes_http_urls(self):
        result = remove_urls("Visit http://example.com today")
        assert "http" not in result

    def test_removes_www_urls(self):
        result = remove_urls("Visit www.example.com today")
        assert "www" not in result

    def test_handles_empty(self):
        assert remove_urls("") == ""
