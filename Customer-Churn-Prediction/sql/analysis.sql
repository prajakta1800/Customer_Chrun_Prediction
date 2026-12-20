SELECT COUNT(*) AS total_customers FROM customers;

SELECT contract_type,
       COUNT(*) AS customer_count,
       ROUND(AVG(churn) * 100, 2) AS churn_percentage
FROM customers
GROUP BY contract_type
ORDER BY churn_percentage DESC;

SELECT internet_service,
       ROUND(AVG(monthly_charges), 2) AS average_monthly_charge
FROM customers
GROUP BY internet_service;
