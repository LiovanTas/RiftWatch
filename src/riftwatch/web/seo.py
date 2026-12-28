"""Index public reference pages using the configured deployment host only."""
import re
from urllib.parse import quote
from xml.etree import ElementTree as ET

from fastapi import FastAPI
from fastapi.responses import PlainTextResponse, Response

PUBLIC = {
    "home.html": "/", "about.html": "/about", "match_review.html": "/lol-match-review",
    "champions.html": "/champions", "swing.html": "/swing", "swing_method.html": "/swing/method",
    "draft.html": "/draft",
    "patches.html": "/patches", "benchmarks.html": "/benchmarks",
}


def origin(domain: str) -> str:
    host = domain.strip().lower()
    if len(host) > 253 or not re.fullmatch(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}", host):
        return ""
    return "https://" + host


def canonical(base, template, champ=None):
    if not base:
        return ""
    if template == "champion.html" and champ and champ.slug:
        return base + "/champions/" + quote(champ.slug, safe="")
    return base + PUBLIC[template] if template in PUBLIC else ""


def register(app: FastAPI, base: str, game_data):
    @app.get("/robots.txt", include_in_schema=False)
    def robots():
        body = "User-agent: *\nDisallow: /api/\nDisallow: /fragments/\n"
        if base:
            body += "Sitemap: " + base + "/sitemap.xml\n"
        return PlainTextResponse(body)

    @app.get("/sitemap.xml", include_in_schema=False)
    def sitemap():
        if not base:
            return Response(status_code=404)
        root = ET.Element("urlset", xmlns="http://www.sitemaps.org/schemas/sitemap/0.9")
        urls = {base + path for path in PUBLIC.values()}
        urls.update(canonical(base, "champion.html", champ) for champ in game_data().champions.values())
        for url in sorted(urls - {""}):
            ET.SubElement(ET.SubElement(root, "url"), "loc").text = url
        return Response(ET.tostring(root, encoding="utf-8", xml_declaration=True), media_type="application/xml")
