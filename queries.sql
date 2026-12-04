-- name: supplier_totals
-- Latest cumulative doses per country and vaccine (QUALIFY + window), then share by manufacturer
WITH latest AS (
  SELECT location, vaccine, total_vaccinations AS doses
  FROM read_csv('{mfr}', sample_size=-1)
  QUALIFY row_number() OVER (PARTITION BY location, vaccine ORDER BY date DESC) = 1
)
SELECT vaccine, sum(doses) AS doses, count(DISTINCT location) AS countries,
       round(100.0 * sum(doses) / sum(sum(doses)) OVER (), 1) AS share_pct
FROM latest GROUP BY vaccine ORDER BY doses DESC;

-- name: country_mix
-- Per-country mRNA share and concentration (Herfindahl index of the manufacturer mix)
WITH latest AS (
  SELECT location, vaccine, total_vaccinations AS doses
  FROM read_csv('{mfr}', sample_size=-1)
  QUALIFY row_number() OVER (PARTITION BY location, vaccine ORDER BY date DESC) = 1
), t AS (
  SELECT location, vaccine, doses, sum(doses) OVER (PARTITION BY location) AS tot FROM latest
)
SELECT location, sum(doses) AS total_doses,
       round(100.0 * sum(doses) FILTER (WHERE vaccine IN ('Pfizer/BioNTech','Moderna')) / sum(doses), 1) AS mrna_share_pct,
       round(sum(power(doses * 1.0 / tot, 2)), 3) AS hhi
FROM t GROUP BY location HAVING sum(doses) > 0 ORDER BY mrna_share_pct DESC;

-- name: monthly_doses
-- Monthly doses by country and vaccine (cumulative -> monthly increments with LAG)
WITH m AS (
  SELECT location, vaccine, strftime(date, '%Y-%m') AS month, max(total_vaccinations) AS cum
  FROM read_csv('{mfr}', sample_size=-1) GROUP BY ALL
)
SELECT location, vaccine, month, year(strptime(month || '-01', '%Y-%m-%d')) AS year,
       greatest(cum - coalesce(lag(cum) OVER (PARTITION BY location, vaccine ORDER BY month), 0), 0) AS doses
FROM m ORDER BY location, vaccine, month;

-- name: rollout
-- Rollout speed per country: first dose, first date at 10% / 40% fully vaccinated, plus static country features
WITH v AS (
  SELECT location, date, total_vaccinations,
         max(people_fully_vaccinated_per_hundred) OVER (PARTITION BY location ORDER BY date) AS cov
  FROM read_csv('{vax}', sample_size=-1)
), r AS (
  SELECT location,
         min(date) FILTER (WHERE total_vaccinations > 0) AS first_dose,
         min(date) FILTER (WHERE cov >= 10) AS d10, min(date) FILTER (WHERE cov >= 40) AS d40,
         max(cov) AS peak_cov
  FROM v GROUP BY location
), s AS (
  SELECT location, any_value(gdp_per_capita) AS gdp, any_value(median_age) AS median_age, any_value(human_development_index) AS hdi,
         any_value(life_expectancy) AS life_exp, any_value(hospital_beds_per_thousand) AS beds, any_value(population) AS population
  FROM read_csv('{covid}', sample_size=-1) WHERE iso_code NOT LIKE 'OWID%' GROUP BY location
)
SELECT r.location, round(peak_cov, 1) AS peak_cov,
       date_diff('day', first_dose, d10) AS days_to_10, date_diff('day', first_dose, d40) AS days_to_40,
       gdp, median_age, hdi, life_exp, beds, population
FROM r JOIN s USING (location) WHERE first_dose IS NOT NULL AND peak_cov IS NOT NULL;
