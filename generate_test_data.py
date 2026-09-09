"""
Génère un jeu de données de test fictif pour le projet RAG-Entreprise.
Entreprise imaginaire : TechNova

Usage:
    python generate_test_data.py
"""

import json
import os
from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

OUTPUT_DIR = Path("data/documents")


def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Documents Word (.docx) — comptes-rendus de réunion
# ---------------------------------------------------------------------------

def create_docx(filename: str, title: str, paragraphs: list[str]):
    doc = Document()
    doc.add_heading(title, level=1)
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(OUTPUT_DIR / filename)
    print(f"[OK] {filename}")


def generate_docx_files():
    create_docx(
        "compte_rendu_reunion_2026_06_10.docx",
        "Compte-rendu réunion technique - 10 juin 2026",
        [
            "Participants : Sophie Martin (Lead Dev), Karim Belaid (DevOps), Julie Renard (Product Owner).",
            "Sujet : migration de l'infrastructure vers Kubernetes.",
            "Décision : la migration débutera le 1er septembre 2026, en commençant par les services non critiques.",
            "Karim Belaid est responsable de la mise en place du cluster de test d'ici fin juillet.",
            "Un point d'avancement sera fait chaque vendredi à 14h.",
        ],
    )

    create_docx(
        "compte_rendu_reunion_2026_06_24.docx",
        "Compte-rendu réunion RH - 24 juin 2026",
        [
            "Participants : Nadia Cherkaoui (RH), l'ensemble des managers d'équipe.",
            "Sujet : mise à jour de la politique de télétravail.",
            "Décision : le télétravail passe à 3 jours par semaine maximum, contre 2 auparavant.",
            "La nouvelle politique entrera en vigueur le 1er août 2026.",
            "Les managers doivent valider les jours de télétravail de leur équipe via l'outil interne 'TimeFlow'.",
        ],
    )

    create_docx(
        "procedure_conges.docx",
        "Procédure de demande de congés",
        [
            "Toute demande de congé doit être soumise au moins 15 jours avant la date de départ souhaitée.",
            "La demande se fait exclusivement via l'outil TimeFlow, section 'Congés'.",
            "Le manager direct dispose de 5 jours ouvrés pour valider ou refuser la demande.",
            "En cas d'absence de réponse au-delà de 5 jours, la demande est considérée comme acceptée.",
            "Les congés non pris au 31 décembre ne sont pas reportables, sauf accord exceptionnel de la RH.",
        ],
    )


# ---------------------------------------------------------------------------
# 2. Documents PDF — documentation technique / rapports
# ---------------------------------------------------------------------------

def create_pdf(filename: str, title: str, paragraphs: list[str]):
    styles = getSampleStyleSheet()
    doc = SimpleDocTemplate(str(OUTPUT_DIR / filename), pagesize=A4)
    story = [Paragraph(title, styles["Title"]), Spacer(1, 20)]
    for p in paragraphs:
        story.append(Paragraph(p, styles["BodyText"]))
        story.append(Spacer(1, 10))
    doc.build(story)
    print(f"[OK] {filename}")


def generate_pdf_files():
    create_pdf(
        "guide_technique_api_interne.pdf",
        "Guide technique - API interne TechNova",
        [
            "L'API interne de TechNova est accessible via https://api.internal.technova.fr.",
            "L'authentification se fait par token JWT, obtenu via l'endpoint /auth/login.",
            "Chaque token a une durée de validité de 24 heures.",
            "Les endpoints principaux sont : /clients, /commandes, /factures et /stock.",
            "Le rate limit est fixé à 1000 requêtes par heure et par utilisateur.",
            "Toute erreur 5xx doit être remontée immédiatement à l'équipe DevOps via le canal Slack #api-alerts.",
        ],
    )

    create_pdf(
        "rapport_incident_2026_05.pdf",
        "Rapport d'incident - Mai 2026",
        [
            "Le 14 mai 2026, une panne du service de facturation a été constatée entre 09h12 et 11h45.",
            "Cause racine : une fuite mémoire sur le microservice 'billing-service' suite au déploiement de la version 2.3.1.",
            "Impact : environ 300 factures n'ont pas pu être générées automatiquement durant la panne.",
            "Résolution : rollback vers la version 2.3.0 effectué à 11h30, résolution complète à 11h45.",
            "Action corrective : ajout de tests de charge automatisés avant chaque déploiement en production.",
        ],
    )

    create_pdf(
        "politique_securite_donnees.pdf",
        "Politique de sécurité des données - TechNova",
        [
            "Toutes les données clients doivent être chiffrées au repos (AES-256) et en transit (TLS 1.3).",
            "L'accès aux bases de données de production est restreint à l'équipe infrastructure, sur validation du CTO.",
            "Toute fuite de données suspectée doit être signalée dans les 2 heures au Délégué à la Protection des Données (DPO).",
            "Les mots de passe des employés doivent être renouvelés tous les 90 jours.",
            "L'accès aux locaux serveurs nécessite un badge et une authentification biométrique.",
        ],
    )


# ---------------------------------------------------------------------------
# 3. Tickets Jira (export JSON simulé)
# ---------------------------------------------------------------------------

def generate_jira_export():
    tickets = [
        {
            "id": "TECH-101",
            "title": "Bug : erreur 500 sur endpoint /factures en pic de charge",
            "status": "Résolu",
            "assignee": "Karim Belaid",
            "priority": "Haute",
            "description": (
                "L'endpoint /factures renvoie une erreur 500 lorsque plus de 50 requêtes "
                "simultanées sont envoyées. Correctif : ajout d'un cache Redis pour réduire "
                "la charge sur la base de données."
            ),
            "created": "2026-04-02",
            "resolved": "2026-04-05",
        },
        {
            "id": "TECH-118",
            "title": "Demande : ajouter un export CSV des commandes",
            "status": "En cours",
            "assignee": "Sophie Martin",
            "priority": "Moyenne",
            "description": (
                "Le service commercial souhaite pouvoir exporter la liste des commandes "
                "du mois au format CSV depuis le tableau de bord interne."
            ),
            "created": "2026-06-01",
            "resolved": None,
        },
        {
            "id": "TECH-124",
            "title": "Migration base de données PostgreSQL 14 vers 16",
            "status": "À faire",
            "assignee": "Karim Belaid",
            "priority": "Haute",
            "description": (
                "Planifier la migration de la base de données de production de PostgreSQL 14 "
                "vers PostgreSQL 16 pendant une fenêtre de maintenance de nuit."
            ),
            "created": "2026-06-20",
            "resolved": None,
        },
    ]
    with open(OUTPUT_DIR / "export_jira_tickets.json", "w", encoding="utf-8") as f:
        json.dump(tickets, f, ensure_ascii=False, indent=2)
    print("[OK] export_jira_tickets.json")


# ---------------------------------------------------------------------------
# 4. Pages Confluence simulées (Markdown)
# ---------------------------------------------------------------------------

def generate_confluence_pages():
    pages = {
        "confluence_onboarding_nouveaux_arrivants.md": """# Onboarding des nouveaux arrivants

## Première semaine

- Jour 1 : remise du matériel (laptop, badge) par l'équipe IT.
- Jour 1 : création des comptes (email, TimeFlow, Slack, GitHub interne).
- Jour 2 : présentation de l'architecture technique par le Lead Dev.
- Jour 3-5 : prise en main de l'environnement de développement avec un mentor désigné.

## Outils obligatoires

Tout nouvel arrivant doit avoir accès à :
- Slack (canal #general et canal de son équipe)
- TimeFlow (gestion des congés et du temps)
- Confluence (documentation interne)
- Le VPN d'entreprise pour accéder aux ressources internes
""",
        "confluence_architecture_technique.md": """# Architecture technique - Vue d'ensemble

## Stack principale

- Backend : FastAPI (Python) pour les microservices
- Frontend : React avec TypeScript
- Base de données : PostgreSQL 14 (migration vers 16 prévue en 2026)
- Cache : Redis
- Orchestration : Kubernetes (migration en cours, cf. compte-rendu du 10 juin 2026)
- CI/CD : GitLab CI

## Microservices principaux

- `billing-service` : gestion de la facturation
- `client-service` : gestion des données clients
- `stock-service` : gestion des stocks et inventaire
""",
    }
    for filename, content in pages.items():
        with open(OUTPUT_DIR / filename, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"[OK] {filename}")


if __name__ == "__main__":
    ensure_dirs()
    print("Génération du jeu de données de test TechNova...\n")
    generate_docx_files()
    generate_pdf_files()
    generate_jira_export()
    generate_confluence_pages()
    print(f"\nTerminé. Fichiers créés dans : {OUTPUT_DIR.resolve()}")