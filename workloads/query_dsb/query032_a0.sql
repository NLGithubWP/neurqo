
select  sum(cs_ext_discount_amt)  as "excess discount amount"
from
   catalog_sales
   ,item
   ,date_dim
where
(i_manufact_id in (207, 219, 257, 603, 826)
or i_manager_id BETWEEN 6 and 35)
and i_item_sk = cs_item_sk
and d_date between '2000-02-03' and
        cast('2000-02-03' as date) + interval '90 day'
and d_date_sk = cs_sold_date_sk
and cs_ext_discount_amt
     > (
         select
            1.3 * avg(cs_ext_discount_amt)
         from
            catalog_sales
           ,date_dim
         where
              cs_item_sk = i_item_sk
          and d_date between '2000-02-03' and
                             cast('2000-02-03' as date) + interval '90 day'
          and d_date_sk = cs_sold_date_sk
          and cs_list_price between 32 and 61
          and cs_sales_price / cs_list_price BETWEEN 30 * 0.01 AND 50 * 0.01
      )
order by sum(cs_ext_discount_amt)
limit 100;


