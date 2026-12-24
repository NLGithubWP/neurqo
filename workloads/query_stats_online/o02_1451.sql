SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2013-04-19 01:41:02'::timestamp AND c.CreationDate>='2013-03-26 09:59:06'::timestamp AND c.Score=1;
