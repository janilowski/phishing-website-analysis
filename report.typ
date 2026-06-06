#set document(
  title: "Klasyfikacja stron phishingowych",
  author: ("Jan Iłowski"),
)
#set page(
  paper: "a4",
  margin: 2.5cm,
  numbering: "1",
)
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "pl")
#set par(justify: true, leading: 0.55em)
#set heading(numbering: "1.")

#let fixed-three(value) = {
  let parts = str(calc.round(float(value), digits: 3)).split(".")
  let whole = parts.at(0)
  let decimal = if parts.len() == 1 { "" } else { parts.at(1) }
  whole + "." + decimal + ("0" * (3 - decimal.len()))
}

#let holdout-results-table(path, limit: 5) = {
  let rows = csv(path, row-type: dictionary)
  table(
    columns: (2.2fr, 1fr, 1.2fr, 1fr),
    inset: 5pt,
    align: horizon,
    [Model], [Accuracy], [Balanced accuracy], [Macro F1],
    ..rows.slice(0, calc.min(limit, rows.len())).map(row => (
      raw(row.model),
      fixed-three(row.accuracy),
      fixed-three(row.balanced_accuracy),
      fixed-three(row.macro_f1),
    )).flatten(),
  )
}

#let cv-results-table(path, limit: 5) = {
  let rows = csv(path, row-type: dictionary)
  table(
    columns: (2.2fr, 1.1fr, 1.2fr, 1.3fr),
    inset: 5pt,
    align: horizon,
    [Model], [Accuracy CV], [Balanced CV], [Macro F1 CV],
    ..rows.slice(0, calc.min(limit, rows.len())).map(row => (
      raw(row.model),
      fixed-three(row.accuracy_mean),
      fixed-three(row.balanced_accuracy_mean),
      fixed-three(row.macro_f1_mean) + " ± " + fixed-three(row.macro_f1_std),
    )).flatten(),
  )
}

#let class-results-table(path) = {
  let rows = csv(path, row-type: dictionary)
  let classes = rows.filter(row =>
    row.class == "phishing" or
    row.class == "suspicious" or
    row.class == "legitimate"
  )
  table(
    columns: (1.5fr, 1fr, 1fr, 1fr, 0.8fr),
    inset: 5pt,
    align: horizon,
    [Klasa], [Precision], [Recall], [F1], [Liczność],
    ..classes.map(row => (
      row.class,
      fixed-three(row.precision),
      fixed-three(row.recall),
      fixed-three(row.f1_score),
      row.support,
    )).flatten(),
  )
}

#align(center)[
  #v(2.2cm)
  #text(size: 22pt, weight: "bold")[Klasyfikacja stron phishingowych]
  #v(0.45cm)
  #text(size: 13pt)[Sprawozdanie z projektu]
  #v(1.1cm)
  #text(size: 11.5pt)[Jan Iłowski]
  #v(0.4cm)
  #text(size: 10.5pt)[maj/czerwiec 2026]
]

#v(1fr)

#pagebreak()


== Wprowadzenie

Phishing to próba wyłudzenia informacji, na przykład loginów i haseł, od kogoś, często wykorzystując spreparowane wiadomości i strony internetowe. Problem jest niezwykle istotny. Coroczne raporty amerykańskiego FBI Internet Crime Complaint Center od lat wskazują na phishing jako najbardziej powszechną formę cyberprzestępczości @fbi_cybercrime. Oszuści często próbują wprowadzić ofiarę w błąd, często wykorzystując wiadomości mailowe wyglądające, jakby pochodziły od znanych instytucji bądź tworzą perfekcyjne kopie zaufanych stron internetowych, chociażby banków, które w tle przesyłają wszystkie wprowadzone informacje do przestępców. Nowe narzędzia sztucznej inteligencji mogą istotnie pomóc oszustom pozwalając na personalizację ataków socjotechnicznych oraz zautomatyzowaną generację zupełnie nowych treści na masową skalę, co utrudnia filtrowanie spamu dostawcom usług mailowych czy złośliwych domen dostawcom internetu.

Celem projektu jest zbudowanie i porównanie modeli klasyfikujących strony internetowe na trzy klasy: phishingowe, podejrzane oraz zwykłe (w zbiorze danych nazywane "legalnymi" — od tego punktu przyjmę tę nomenklaturę na rzecz spójności). Zmienną przewidywaną jest `Result`. Predyktorami jest dziewięć cech opisujących własności strony, między innymi stan SSL, długość adresu URL, ruch w sieci, wiek domeny oraz obecność adresu IP w URL. Wspomnę, że na podstawie moich osobistych doświadczeń przewiduję, że najważniejszymi predyktorami podejrzanych stron internetowych będzie: niski wiek domeny, niski poziom ruchu względem stron legalnych — zobaczymy, czy moje hipotezy znajdą odzwierciedlenie w zbiorze danych. 

Analiza wykorzystuje zbiór Website Phishing z repozytorium UCI Machine Learning Repository @uci_website_phishing. Zbiór zawiera 1353 obserwacje i nie zawiera braków danych. Wszystkie cechy mają prostą postać kodów liczbowych, najczęściej `-1`, `0` i `1`. Wartości te odpowiadają stanom opisanym w dokumentacji zbioru, takim jak phishingowy, podejrzany i "legalny". W projekcie traktuję więc te zmienne jako cechy dyskretne, a nie jako pomiary ciągłe.

W pracy porównam metody omawiane na zajęciach, w tym regresję logistyczna, LDA, QDA, k najbliższych sąsiadów, naiwny klasyfikator Bayesa, drzewa decyzyjne, lasy losowe oraz boosting. Modele ocenię nie tylko na podstawie dokładności, ale także przez miary uwzględniające niezbalansowanie klas, takie jak balanced accuracy, macro F1 oraz wyniki dla poszczególnych klas.

== Eksploracyjna analiza danych

Zbiór zawiera 1353 obserwacje. Klasa phishingowa ma 702 obserwacje, klasa legalna 548 obserwacji, a klasa podejrzana 103 obserwacje. Dane nie są więc równo zbalansowane. Najmniejsza klasa jest istotna, ponieważ część prostych miar, na przykład sama dokładność, może słabo opisywać jakość klasyfikacji tej klasy.

#figure(
  image("./outputs/figures/class_balance.svg", width: 80%),
  caption: [Liczebność klas zmiennej `Result`.],
)

Poniżej zebrałem wszystkie cechy ze zbioru danych w jednej tabeli oraz znaczenie ich kodowań (`-1`,  `0`, `1`).

#table(
  columns: (auto, 1fr, 1fr, 1fr),
  inset: 7pt,
  align: center,
  [Cecha], [Wartość `1`], [Wartość `0`], [Wartość `-1`],

  [`SFH`],
  [Formularz wysyła dane do tej samej lub prawidłowej domeny.],
  [Formularz wysyła dane do innej domeny.],
  [Obsługa formularza jest pusta albo ustawiona na `about:blank`.],

  [`popUpWindow`],
  [Brak podejrzanego zbierania danych przez okno pop-up.],
  [Podejrzane zachowanie okna pop-up.],
  [Dane lub dane logowania są zbierane przez okno pop-up.],

  [`SSLfinal_State`],
  [Strona używa HTTPS i ma poprawny, zaufany certyfikat SSL.],
  [HTTPS/SSL występuje, ale jest wątpliwy.],
  [Brak HTTPS, niepoprawny certyfikat SSL albo niezaufany wystawca.],

  [`Request_URL`],
  [Obiekty strony, np. obrazy i multimedia, są ładowane głównie z tej samej domeny.],
  [Część obiektów strony jest ładowana z zewnętrznych domen.],
  [Duża część obiektów strony jest ładowana z zewnętrznych domen.],

  [`URL_of_Anchor`],
  [Linki w znacznikach `<a>` prowadzą głównie do prawidłowych adresów lub tej samej domeny.],
  [Część linków w znacznikach `<a>` jest podejrzana.],
  [Wiele linków jest zewnętrznych, pustych, typu `#` albo JavaScript-only.],

  [`web_traffic`],
  [Strona ma wysoki lub rozpoznawalny ruch.],
  [Strona ma niski albo słaby ranking ruchu.],
  [Brak danych o ruchu albo strona nie jest rozpoznawana w bazie ruchu.],

  [`URL_Length`],
  [Adres URL ma normalną lub krótką długość, zwykle mniej niż 54 znaki.],
  [Adres URL ma średnią długość, zwykle od 54 do 75 znaków.],
  [Adres URL jest długi, zwykle więcej niż 75 znaków.],

  [`age_of_domain`],
  [Domena jest wystarczająco stara, zwykle ponad 1 rok.],
  [Wartość niewystępująca w lokalnym pliku danych.],
  [Domena jest zbyt nowa, zwykle 1 rok lub mniej.],

  [`having_IP_Address`],
  [W lokalnym pliku danych: adres URL zawiera adres IP.],
  [W lokalnym pliku danych: adres URL nie zawiera adresu IP.],
  [Wartość niewystępująca w lokalnym pliku danych.],

  [`Result`],
  [Strona legalna.],
  [Strona podejrzana.],
  [Strona phishingowa.],
)

#pagebreak()

Wszystkie predyktory są dyskretne i mają po dwa lub trzy możliwe poziomy. (Nie ma braków danych.) Wykresy rozkładów pokazują, że część cech ma wyraźnie różne rozkłady w klasach. Dotyczy to zwłaszcza `SFH` (sprawdza czy dane z formularza, jeśli takowy występuje, jest przesyłany do tej samej domeny, na której się on znajduje), `SSLfinal_State` oraz `popUpWindow`.

#figure(
  image("./outputs/figures/feature_distributions_by_class.svg", width: 100%),
  caption: [Rozkłady wartości cech z podziałem na klasy.],
)

#pagebreak()

Do wstępnej oceny zależności między cechami użyłem współczynnika Cramera V. Jest to miara zależności dla zmiennych kategorycznych. Najsilniejszy związek ze zmienną celu mają `SFH`, `SSLfinal_State` i `popUpWindow`. Słabszy związek ma `having_IP_Address`, co nie oznacza, że cecha jest bezużyteczna, ale sugeruje, że samodzielnie wnosi mniej informacji niż główne cechy.

#figure(
  image("./outputs/figures/feature_association_heatmap.svg", width: 95%),
  caption: [Zależności między cechami mierzone współczynnikiem Cramera V.],
)

== Przetwarzanie wstępne

Nie usunąłem żadnej cechy przed modelowaniem. Cechy mają małą liczbę poziomów, więc ich reprezentacja zależy od typu modelu.

Dane podzieliłem na zbiór treningowy i testowy w proporcji 80/20. Użyłem podziału stratyfikowanego, aby zachować podobny udział klas w obu częściach danych. Zbiór treningowy zawiera 1082 obserwacje, a zbiór testowy 271 obserwacji. W zbiorze testowym znalazło się 140 stron phishingowych, 21 podejrzanych i 110 legalnych.

W dalszej analizie stosuję dwa warianty reprezentacji cech. Pierwszy pozostawia oryginalne kody stanów i ma 9 kolumn. Używam go tam, gdzie taka interpretacja jest wystarczająca, na przykład w drzewach lub jako prosty wariant dla regresji logistycznej. Drugi wariant używa kodowania one-hot wszystkich poziomów cech i ma 25 kolumn. Jest przeznaczony głównie dla metod opartych na odległości oraz jako kontrola wpływu arbitralnego kodowania `-1`, `0`, `1`.

Wszystkie transformacje wykonuję wewnątrz pipeline'ów uczonych wyłącznie na zbiorze treningowym. Ogranicza to ryzyko wycieku informacji ze zbioru testowego do procesu dopasowania modeli @sklearn_pipelines. Zbiór testowy pozostawiam poza porównaniem i wyborem modeli; wykorzystuję go dopiero do jednorazowej oceny modelu wskazanego przez walidację krzyżową.

== Pierwsze modele klasyfikacyjne

W pierwszym etapie porównałem modele bazowe, regresję logistyczną oraz klasyczne klasyfikatory omawiane na zajęciach. Porównanie przeprowadziłem za pomocą pięciokrotnej stratyfikowanej walidacji krzyżowej wyłącznie na zbiorze treningowym. Analizuję accuracy, balanced accuracy oraz macro F1. Ostatnia z tych miar jest głównym kryterium wyboru, ponieważ klasa podejrzana jest mniej liczna od pozostałych @sklearn_metrics.

=== Modele bazowe

Modele bazowe nie wykorzystują rzeczywistej zależności między cechami i klasą. Pierwszy z nich zawsze przewiduje najczęstszą klasę, czyli phishing. Drugi losuje klasy zgodnie z ich rozkładem w zbiorze treningowym. Ich rola jest kontrolna: pokazują, jaki wynik można uzyskać bez właściwego modelowania.

Model większościowy osiągnął w walidacji średnią accuracy 0.519, ale macro F1 tylko 0.228. Wynik ten pokazuje, że sama dokładność jest myląca: model poprawnie rozpoznaje tylko klasę phishingową i całkowicie pomija klasy podejrzane oraz legalne. Losowy model stratyfikowany osiągnął średnie macro F1 równe 0.329.

=== Regresja logistyczna

Regresja logistyczna modeluje prawdopodobieństwa klas przez liniową kombinację cech. W analizie użyto dwóch wariantów. Pierwszy pozostawia oryginalne kody cech. Drugi używa kodowania one-hot oraz dobiera siłę regularizacji na podstawie walidacji krzyżowej.

Założenie liniowego wpływu cech na logarytm szans jest uproszczeniem. Dlatego wariant one-hot jest istotny: nie wymusza, aby odległość między `-1` i `0` była taka sama jak między `0` i `1`. W walidacji krzyżowej regresja logistyczna z one-hot uzyskała średnie macro F1 równe 0.683, więcej niż wariant z kodami stanów, dla którego wynik wyniósł 0.622. Potwierdza to, że sposób reprezentacji kilkuwartościowych cech ma znaczenie.

=== LDA, QDA, kNN i naiwny Bayes

LDA i QDA są klasycznymi modelami dyskryminacyjnymi. Ich założenia są słabo dopasowane do tego zbioru, ponieważ cechy są dyskretne i mają niewiele poziomów. LDA zakłada podobną macierz kowariancji w klasach, a QDA osobne macierze kowariancji. Dla QDA zastosowano regularizację, ponieważ klasa podejrzana jest mała.

kNN klasyfikuje obserwację na podstawie najbliższych przykładów ze zbioru treningowego. Dla tego modelu użyto kodowania one-hot, aby nie narzucać arbitralnej odległości między kodami cech. Liczbę sąsiadów dobrano w walidacji krzyżowej.

Naiwny klasyfikator Bayesa jest naturalny dla cech dyskretnych, ale zakłada warunkową niezależność cech przy znanej klasie. EDA pokazała zależności między częścią cech, więc to założenie jest uproszczone.

Najlepszy wynik w tej grupie uzyskał kNN z kodowaniem one-hot. W walidacji krzyżowej na zbiorze treningowym osiągnął średnią accuracy 0.877, balanced accuracy 0.777 i macro F1 0.804. Jest to wyraźnie lepszy wynik niż dla pozostałych modeli tej grupy, dlatego kNN przechodzi do końcowego porównania jako najmocniejszy model klasyczny.

#figure(
  image("./outputs/figures/first_model_comparison.svg", width: 100%),
  caption: [Porównanie pierwszych modeli w walidacji krzyżowej na zbiorze treningowym.],
)

Na tym etapie wniosek jest następujący: sposób reprezentacji cech ma duże znaczenie. Niższe macro F1 i balanced accuracy modeli korzystających bezpośrednio z kodów stanów wskazują na mniej równomierną jakość między klasami. Kodowanie one-hot poprawia wyniki regresji logistycznej i pozwala sensownie zastosować kNN.

== Modele drzewiaste

W kolejnym etapie zastosowano trzy modele drzewiaste: pojedyncze drzewo decyzyjne z ograniczeniem złożoności, las losowy oraz gradient boosting. Modele te dobrze pasują do danych dyskretnych, ponieważ nie wymagają normalności, liniowości ani skalowania cech. Nadal trzeba jednak kontrolować przeuczenie, zwłaszcza przy małej klasie podejrzanej.

Pojedyncze drzewo ograniczono przez maksymalną głębokość, minimalną liczność liścia oraz parametr `ccp_alpha`. Taki model jest czytelny, ale jego wynik może zależeć od pojedynczych podziałów. Las losowy zmniejsza tę niestabilność przez łączenie wielu drzew. Boosting buduje sekwencję płytkich drzew, które poprawiają błędy poprzednich etapów.

Najlepszym modelem drzewiastym w walidacji krzyżowej okazał się las losowy. Uzyskał średnią accuracy 0.897, balanced accuracy 0.828 i macro F1 0.841. Odchylenie standardowe macro F1 wyniosło 0.050, co wskazuje na pewną zmienność między foldami wynikającą między innymi z małej klasy podejrzanej. Pojedyncze drzewo osiągnęło średnie macro F1 0.756, a boosting 0.708 @sklearn_cross_validation.

#figure(
  image("./outputs/figures/tree_model_comparison.svg", width: 90%),
  caption: [Porównanie modeli drzewiastych w walidacji krzyżowej na zbiorze treningowym.],
)

Las losowy przewyższa kNN w średnim macro F1, balanced accuracy i accuracy obliczonych na tych samych foldach treningowych. Jest więc kandydatem do wyboru końcowego bez potrzeby sprawdzania wyników zbioru testowego.

== Sprawdzenie założeń

Założenia modeli sprawdziłem przed interpretacją wyników. W tym zbiorze głównym problemem nie są braki danych, lecz dyskretny charakter predyktorów, mała klasa podejrzana oraz zależności między częścią cech. Nie wszystkie założenia można zweryfikować pojedynczym testem statystycznym. Oceniam je więc na podstawie struktury danych, wyników EDA, sposobu kodowania predyktorów i stabilności wyników w walidacji krzyżowej. Zestawienie poniżej podsumowuje znaczenie tych ograniczeń dla każdego modelu.

#table(
  columns: (1.2fr, 2.2fr, 2fr, 2.2fr),
  inset: 5pt,
  align: horizon,
  [Model], [Założenie lub ryzyko], [Sposób kontroli], [Wniosek],
  [`baseline`], [Nie zakłada zależności cech z klasą.], [Porównanie z rozkładem klas i właściwymi modelami.], [Wyłącznie punkt odniesienia.],
  [`logistic`], [Addytywny wpływ cech na logarytm szans; ryzyko narzucenia liniowości kodom.], [Porównanie kodów stanów z kodowaniem one-hot i regularizacją.], [Wariant one-hot jest lepiej dopasowany do tych danych.],
  [`LDA`], [Wielowymiarowa normalność i wspólna macierz kowariancji klas.], [Cechy mają tylko dwa lub trzy poziomy i nie są ciągłe.], [Założenia są wyraźnie naruszone; model jest punktem porównania.],
  [`QDA`], [Normalność i osobne, stabilnie oszacowane macierze kowariancji.], [Klasa podejrzana ma 82 obserwacje treningowe; zastosowano regularizację.], [Wynik wymaga ostrożnej interpretacji.],
  [`kNN`], [Odległość między obserwacjami musi mieć sens.], [Kodowanie one-hot oraz dobór `k` w walidacji krzyżowej.], [Reprezentacja jest adekwatna, ale wynik zależy od `k`.],
  [`CategoricalNB`], [Warunkowa niezależność cech przy znanej klasie.], [Zależności między predyktorami oceniono współczynnikiem Cramera V.], [Założenie jest uproszczone, mimo właściwego typu danych.],
  [`decision_tree`], [Ryzyko dużej wariancji i dopasowania do szumu.], [Ograniczenie głębokości i liczności liści oraz przycinanie `ccp_alpha`.], [Model jest czytelny, ale mniej stabilny od zespołów drzew.],
  [`random_forest`], [Ryzyko przeuczenia i niestabilnej ważności cech.], [Losowanie cech, kontrola liści i porównanie wyników między foldami.], [Model dobrze pasuje do danych i ma stabilne wyniki walidacyjne.],
  [`boosting`], [Ryzyko przeuczenia kolejnych drzew do błędów treningowych.], [Płytkie drzewa, małe tempo uczenia i walidacja krzyżowa.], [Model jest dopuszczalny, ale uzyskuje niższe macro F1 niż las losowy.],
)

Najpoważniejsze naruszenia dotyczą LDA i QDA, ponieważ rozkłady kilkuwartościowych cech nie mogą być dobrze opisane rozkładem normalnym. Założenie niezależności w naiwnym Bayesie także nie jest spełnione, co pokazują zależności widoczne w EDA. kNN z kodowaniem one-hot i modele drzewiaste są lepiej dopasowane do struktury predyktorów, ale nadal wymagają kontroli hiperparametrów i stabilności. Wybór modelu końcowego opieram zatem jednocześnie na macro F1, balanced accuracy, walidacji krzyżowej i zgodności metody z charakterem danych.

== Porównanie modeli

Końcowe porównanie obejmuje wszystkie modele z wcześniejszych etapów. Całą selekcję przeprowadzam na zbiorze treningowym. Główne kryterium stanowi średnie macro F1 z walidacji krzyżowej, ponieważ każda klasa ma wtedy podobny wpływ na ocenę. Jako kryteria dodatkowe wykorzystuję balanced accuracy i accuracy, a odchylenie standardowe informuje o stabilności wyniku.

#cv-results-table("./outputs/tables/model_cv_results.csv")

Najlepszy średni wynik macro F1 uzyskał las losowy: 0.841. Kolejny był kNN z kodowaniem one-hot z wynikiem 0.804. Las losowy miał również wyższą balanced accuracy (0.828 wobec 0.777) i accuracy (0.897 wobec 0.877). Na tej podstawie, przed sprawdzeniem holdoutu, wybrałem las losowy jako model końcowy.

#figure(
  image("./outputs/figures/model_comparison.svg", width: 100%),
  caption: [Porównanie wszystkich modeli w walidacji krzyżowej na zbiorze treningowym.],
)

Po zakończeniu selekcji dopasowałem las losowy do całego zbioru treningowego i jednokrotnie oceniłem na nietkniętym zbiorze testowym. Uzyskane wyniki są następujące:

#holdout-results-table("./outputs/tables/model_test_results.csv")

Wynik holdout jest zgodny z walidacją: accuracy wynosi 0.893, balanced accuracy 0.831, a macro F1 0.848. Brak dużego spadku względem średniej CV nie wskazuje na silne przeuczenie do zbioru treningowego.

#class-results-table("./outputs/tables/best_model_classification_report.csv")

Klasa podejrzana pozostaje najtrudniejsza: jej recall wynosi 0.667, podczas gdy dla phishingu i stron legalnych przekracza 0.90. Model rozpoznał 14 z 21 stron podejrzanych; trzy zaklasyfikował jako phishing, a cztery jako legalne. Wynik tej klasy należy interpretować ostrożnie ze względu na małą liczność.

#figure(
  image("./outputs/figures/best_model_confusion_matrix.svg", width: 70%),
  caption: [Macierz pomyłek lasu losowego na końcowym zbiorze testowym.],
)

== Interpretowalność

Dla wybranego modelu końcowego obliczyłem dwa typy ważności cech. Pierwszy to ważność wbudowana w las losowy, oparta na spadku nieczystości w drzewach. Drugi to permutation importance, czyli spadek macro F1 po losowym przemieszaniu wartości danej cechy na zbiorze testowym. Analizę tę wykonałem dopiero po zakończeniu wyboru modelu @sklearn_permutation_importance.

Obie metody wskazują podobny zestaw istotnych predyktorów. Najważniejsze są `SFH`, `SSLfinal_State`, `URL_of_Anchor`, `Request_URL` i `URL_Length`. Cechy `having_IP_Address` oraz `age_of_domain` mają mały wpływ w permutation importance. Dla `age_of_domain` wynik jest lekko ujemny, co oznacza, że po przemieszaniu tej cechy wynik testowy nie pogorszył się w średniej z powtórzeń. Nie należy tego interpretować jako rzeczywistego efektu ochronnego, lecz jako sygnał małej przydatności tej cechy w dopasowanym modelu.

#figure(
  image("./outputs/figures/tree_feature_importance.svg", width: 85%),
  caption: [Ważność cech według lasu losowego.],
)

#figure(
  image("./outputs/figures/tree_permutation_importance.svg", width: 85%),
  caption: [Permutation importance dla lasu losowego, metryka macro F1.],
)

Wykresy partial dependence przygotowano dla trzech najważniejszych cech według permutation importance i dla klasy phishingowej. Ich rola jest pomocnicza: pokazują przeciętną zmianę predykcji przy zmianie jednej cechy, ale dla cech dyskretnych z niewielką liczbą poziomów nie należy ich traktować jak gładkich zależności funkcyjnych.

#figure(
  image("./outputs/figures/tree_pdp.svg", width: 100%),
  caption: [Partial dependence dla najważniejszych cech i klasy phishingowej.],
)

Nie użyto SHAP w głównej analizie. Dla tego zbioru liczba cech jest mała, a ważność cech, permutation importance, macierze pomyłek i PDP dają wystarczającą interpretację bez dokładania kolejnego narzędzia.

== Podsumowanie

Analizowane modele nadają się do klasyfikacji stron w tym zbiorze, ale ich przydatność zależy od sposobu kodowania cech i od wybranej miary oceny. Modele bazowe pokazują, że sama accuracy może być myląca. Model większościowy ma wynik accuracy powyżej 0.5, ale nie rozpoznaje klas podejrzanych i legalnych w użyteczny sposób.

Model końcowy wybrałem wyłącznie na podstawie walidacji krzyżowej zbioru treningowego. Las losowy uzyskał najwyższe średnie macro F1 (0.841), balanced accuracy (0.828) i accuracy (0.897). Na nietkniętym wcześniej holdoucie osiągnął macro F1 0.848, balanced accuracy 0.831 i accuracy 0.893. Zbliżone wyniki obu etapów wspierają wniosek, że model dobrze generalizuje w obrębie tego zbioru.

kNN z kodowaniem one-hot był drugim modelem w walidacji krzyżowej z macro F1 0.804. Nadal jest sensowną metodą dla tych danych, ale nie został wybrany, ponieważ ustępował lasowi losowemu we wszystkich trzech głównych średnich metrykach CV. Holdout nie był używany do rozstrzygania między tymi modelami.

Najtrudniejsza pozostaje klasa podejrzana. Ma tylko 103 obserwacje w całym zbiorze i 21 w zbiorze testowym. Pojedyncze błędy tej klasy mocno wpływają na recall i F1. Z tego powodu wnioski dla klasy podejrzanej są mniej stabilne niż dla klas phishingowych i legalnych.

Najważniejsze predyktory według modelu lasu losowego to `SFH`, `SSLfinal_State`, `URL_of_Anchor`, `Request_URL` i `URL_Length`. Jest to zgodne z intuicją: cechy opisujące formularz, SSL i strukturę adresu URL są naturalnie związane z rozpoznawaniem stron phishingowych. Słabszy wpływ cech `having_IP_Address` i `age_of_domain` oznacza, że same w sobie nie wystarczają do dobrej klasyfikacji w tym zbiorze.

Główne ograniczenia analizy wynikają z charakteru danych. Zbiór jest mały, cechy są już przetworzone do kilku kodów, a dokumentacja nie daje pełnego kontekstu procesu ich tworzenia. Modele mogą więc dobrze działać na tym zbiorze, ale nie oznacza to automatycznie dobrej skuteczności dla nowych, współczesnych stron internetowych bez dodatkowej walidacji.

#bibliography("refs.bib")
