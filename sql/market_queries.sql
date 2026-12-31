-- Historical listing coverage by state, not transaction volume.
SELECT COALESCE(state, 'Unknown') AS state, COUNT(*) AS listings,
       ROUND(AVG(asking_price_aud), 2) AS mean_asking_price_aud
FROM vehicles
GROUP BY COALESCE(state, 'Unknown')
ORDER BY listings DESC;

-- Most common makes in the observed sample (not market share).
SELECT brand, COUNT(*) AS listings
FROM vehicles
GROUP BY brand
ORDER BY listings DESC
LIMIT 10;

-- Vehicle age by model-year cohort in Victoria (cross-sectional snapshot).
SELECT year AS model_year, COUNT(*) AS listings,
       ROUND(AVG(asking_price_aud), 2) AS mean_asking_price_aud
FROM vehicles
WHERE state = 'VIC'
GROUP BY year
HAVING COUNT(*) >= 30
ORDER BY year;
