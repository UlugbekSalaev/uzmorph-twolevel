"""Natijalar papkasi: odatda results/ va gated_model/results/. verify.py saqlangan modellarning yangi bashoratlarini
alohida papkaga yozadi va hisobot skriptlarini shu papkaga yo'naltiradi (UZMORPH_RESULTS muhit o'zgaruvchisi)."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_BASE = os.environ.get('UZMORPH_RESULTS')
RESULTS = os.path.join(_BASE, 'results') if _BASE else os.path.join(ROOT, 'results')
GATED_RESULTS = os.path.join(_BASE, 'gated_model', 'results') if _BASE else os.path.join(ROOT, 'gated_model', 'results')
