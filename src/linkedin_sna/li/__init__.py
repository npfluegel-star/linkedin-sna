"""Full-export layer: load every relevant CSV and resolve entities into one table.

Phase 1 (the parent package) works off ``Connections.csv`` alone. This subpackage
consumes a *complete* LinkedIn "Get a copy of your data" export — messages,
invitations, learning, ad-targeting, profile, positions — and joins them into a single
person-level table that every Phase-2 analysis module builds on.
"""
