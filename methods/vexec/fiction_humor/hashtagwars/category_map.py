#!/usr/bin/env python3
"""Hand-classification of the 40 #HashtagWars contest categories (the
`group` column of datasets/humor/hashtagwars/dense_standard/data.csv) into
"references a real, nameable entity class" vs. not.

This classification is itself a JUDGMENT CALL (a human reading of what each
contest hashtag's format implies), applied UNIFORMLY to every row in a
category -- it does not look at any individual tweet's text or its label.
It is the necessary first stage of V-exec check #32 (referenced-entity
existence): only categories in ENTITY_CATEGORIES get a Wikidata lookup at
all; the rest ("Redneck_In_3_Words", "If_I_Were_President", ...) have no
fixed external referent to check against and are reported as such in the
funnel, not silently dropped.

`hint_keywords` are substrings checked (case-insensitively) against a
Wikidata search hit's `description` field, used to decide whether the
resolved entity is plausibly of the right class (a film for a movie
category, etc.) -- "label match within the category class where
determinable" per the check's spec. A hit whose description doesn't contain
ANY hint keyword is treated as class-unconfirmed (see build_features.py).
"""

ENTITY_CATEGORIES = {
    # movies
    "Make_A_Movie_Sick": ("movie", ["film"]),
    "Ocean_Movies": ("movie", ["film"]),
    "Florida_A_Movie": ("movie", ["film"]),
    "Add_A_Woman_Improve_A_Movie": ("movie", ["film"]),
    "Ruin_A_Christmas_Movie": ("movie", ["film"]),
    "GOP_Movies": ("movie", ["film"]),
    # books
    "Crapper_Books": ("book", ["novel", "book"]),
    "Science_A_Book": ("book", ["novel", "book"]),
    "Cat_Books": ("book", ["novel", "book"]),
    # TV shows
    "NSFW_Shows": ("tv_show", ["television series", "tv series"]),
    "Historical_TV_Shows": ("tv_show", ["television series", "tv series"]),
    # songs
    "Internet_The_Beatles": ("song", ["song", "single"]),
    "Hangover_Songs": ("song", ["song", "single"]),
    "Cereal_Songs": ("song", ["song", "single"]),
    "Dad_Songs": ("song", ["song", "single"]),
    "One_Letter_Off_Songs": ("song", ["song", "single"]),
    "GOP_Songs": ("song", ["song", "single"]),
    "Gentler_Songs": ("song", ["song", "single"]),
    "Drunk_Carols": ("song", ["christmas carol", "song", "carol"]),
    # plays
    "Ruin_Shakespeare": ("play", ["play", "tragedy", "comedy"]),
    # people (celebrities)
    "Celebri_Trees": ("person", ["actor", "musician", "politician", "celebrity", "person",
                                  "singer", "comedian", "athlete"]),
    "College_Celebs": ("person", ["actor", "musician", "politician", "celebrity", "person",
                                   "singer", "comedian", "athlete"]),
    "Ocean_Celebs": ("person", ["actor", "musician", "politician", "celebrity", "person",
                                 "singer", "comedian", "athlete"]),
    "Pizzalebrities": ("person", ["actor", "musician", "politician", "celebrity", "person",
                                   "singer", "comedian", "athlete"]),
    "Holiday_Celebs": ("person", ["actor", "musician", "politician", "celebrity", "person",
                                   "singer", "comedian", "athlete"]),
    # fictional characters (superheroes) -- distinct class from real people
    "Political_Superheroes": ("fictional_character",
                               ["superhero", "fictional character", "comics character", "comic"]),
}

# Categories with NO fixed external referent (a numeric/word constraint, an
# open-ended "add X to anything" formula, or a broad topic with no single
# nameable title) -- listed explicitly so the funnel can report them as
# "excluded by category, not attempted" rather than as coverage failures.
NON_ENTITY_CATEGORIES = [
    "Redneck_In_3_Words", "Make_A_Quote_Dirty", "Best_Weekend_In_5_Words",
    "Internet_The_Past", "Better_Halftime_Shows", "America_In_4_Words",
    "Spring_Break_In_4_Words", "Scary_Story_In_5_Words", "Bad_Kickstarter_In_5_Words",
    "If_I_Were_President", "Autumn_In_3_Words", "Cat_History",
    "Add_The_Rock_Improve_Anything", "Marriage_Advice_In_3_Words",
]
