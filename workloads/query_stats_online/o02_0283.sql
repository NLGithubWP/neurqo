SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2010-07-25 18:43:02'::timestamp AND c.CreationDate>='2014-08-15 06:25:36'::timestamp AND c.Score=0;
