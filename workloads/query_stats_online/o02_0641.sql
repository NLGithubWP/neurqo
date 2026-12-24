SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2012-10-20 02:55:14'::timestamp AND c.CreationDate<='2011-03-18 05:06:51'::timestamp AND c.Score=0;
