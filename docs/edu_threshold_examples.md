# Educational-quality thresholds: examples (Bokmål)

Samples drawn from the HPLT 4.0 inventory run (`analysis/stats_nobeng32k`, 1 in 200 documents, first 300 characters shown).
Chosen rule for the educational subset (mixtures B1/B2): **bsc-edu ≥ 2.5 or propella-4b educational value = high**.


## Observations (reading the samples)

- **bsc-edu 0** and **propella none/minimal**: advertising and spam, including adult and pharmacy spam that survives the HPLT cleaning. These documents are kept in the general pool (mixture A) but never enter the educational subset.
- **bsc-edu 1–2**: everyday web text (property ads, court-case summaries, personal blogs, opinion pieces): fluent Norwegian but not instructional.
- **bsc-edu ≥ 3** and **propella high**: explanatory and academic text (a model of communication, the anatomy of the ear, a peer-reviewed literature article, a public procurement guide).
- Conclusion: a threshold of **2.5** separates instructional text from general web text; propella "high" adds academic/guidance documents that bsc-edu misses. No bsc-edu = 4 document appeared in the 1-in-200 sample (scores ≥ 3.5 are rare, <1% of tokens).
- Follow-up: an adult-content filter for the general pool should be considered before the production run.

## bsc-edu

### bsc-edu = 0

> _[example omitted: adult / pharmacy spam]_

> _[example omitted: adult / pharmacy spam]_

### bsc-edu = 1

> 44. Oppsummering etter rettsaken 27.01.2019 Vi har gjennom dokumentasjonen og vitneuttalelser fått avklart at omorganiseringen som ble satt i gang, ikke skyldtes krav fra NAV. Det forelå heller ingen økonomiske beregninger i forkant av prosessen, noe det faktisk finnes protokolltilførsel på etter et …

> En bygge hus med utleiedel kan finansiere boligdrømmen og være en kilde til sikkert inntekt i fremtiden. En utleiedel kan være en hybel eller praktikantdel 5 fordeler med utleiedel. Stadig flere vurderer å bygge hus med utleiedel på grunn av alle fordelene som kommer med et slikt hus. Folk har ulike …

### bsc-edu = 2

> I dag kommer siste innlegg i en serien på 6, hvor jeg har tatt for meg ulike tema innen lydterapi som jeg mener er viktig for å kunne danne seg et godt helhetsinntrykk av hva denne behandlingsformen innebærer og tilbyr. Dette har vært et meget nitidig og omfattende arbeid med mange timer og tekopper …

> Test viser at mens tekst med jødehat slettes umiddelbart, lar Aftenposten muslimhets med samme tekst bli liggende. I artikkelen «Rasisme 2.0» i dagens utgave av Ny Tid avdekkes påfallende forskjeller på hva slags rasisme som sensureres i nettdebatten. I mai og juni gjennomførte Antirasistisk senter  …

### bsc-edu = 3 (above threshold)

> Kommunikasjonsmodellen. Kommunikasjonsmodellen forklarer og skisserer hvordan kommunikasjon mellom to parter foregår. Modellen er også et nyttig verktøy dersom du ønsker å analysere en hvilken som helst form for kommunikasjon, for eksempel i forbindelse med markedsføring Med denne modellen får du hj …

> Det ytre øret (øremuslingen og øregangen) fanger opp lydbølgene fra omgivelsene. Lydbølgene føres videre innover øregangen, hvor de etterhvert når trommehinnen. Trommehinnen er en fleksibel membran som begynner å vibrere når den treffes av lydbølgene (1) Om oppbygning og funksjon til øret hos mennes …

### bsc-edu = 4 (above threshold)

_no sample_

## propella_edu

### propella_edu = none

> _[example omitted: adult / pharmacy spam]_

> Table of Contents Våre innspill kan inneholde forslag til endringer som kan ha juridiske aspekter foreningen ikke har ressurser til å kartlegge, og dermed blir spillekontoen automatisk registrert med spillerens opplysninger. Jeg kan ikke fri meg fra å tanken om at alle disse pengene som er gitt i ma …

### propella_edu = minimal

> _[example omitted: adult / pharmacy spam]_

> Til mitt barnebarn; En utfyllingsbok er en flott bok. Denne boken er skrevet av forfatteren Terese Öman Terese Öman 08/27/2010. Last ned bøker på vår hjemmeside lesclefsdor2018seoul.org Til mitt barnebarn er et album med minner for besteforeldre til å fylle ut og dele sin livshistorie med sine barne …

### propella_edu = basic

> 44. Oppsummering etter rettsaken 27.01.2019 Vi har gjennom dokumentasjonen og vitneuttalelser fått avklart at omorganiseringen som ble satt i gang, ikke skyldtes krav fra NAV. Det forelå heller ingen økonomiske beregninger i forkant av prosessen, noe det faktisk finnes protokolltilførsel på etter et …

> Test viser at mens tekst med jødehat slettes umiddelbart, lar Aftenposten muslimhets med samme tekst bli liggende. I artikkelen «Rasisme 2.0» i dagens utgave av Ny Tid avdekkes påfallende forskjeller på hva slags rasisme som sensureres i nettdebatten. I mai og juni gjennomførte Antirasistisk senter  …

### propella_edu = moderate

> I dag kommer siste innlegg i en serien på 6, hvor jeg har tatt for meg ulike tema innen lydterapi som jeg mener er viktig for å kunne danne seg et godt helhetsinntrykk av hva denne behandlingsformen innebærer og tilbyr. Dette har vært et meget nitidig og omfattende arbeid med mange timer og tekopper …

> _[example omitted: adult / pharmacy spam]_

### propella_edu = high (above threshold)

> Per Thomas Andersen: Fortelling og følelse. En studie i affektiv narratologi - Side: 199-205 - DOI: https://doi.org/10.18261/issn.1500-1989-2017-02-08 - Publisert på Idunn: 2017-05-18 - Publisert: 2017-05-18 - Creative Commons (CC BY-NC 4.0) Fortelling og følelse. En studie i affektiv narratologi Os …

> 1 Lær å styre risiko ved innovative anskaffelser VEILEDER RISIKOSTYRING INNOVATIVE ANSKAFFELSER 1 2 Innhold Don t focus so much on taking risks, per se, but on taking the risks OUT of big and bold ideas. Innledning 5 Innovasjon og anskaffelser 7 Faser i risikostyringsmetoden 9 Identifisere mål og kr …
