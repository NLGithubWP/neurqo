SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2013-01-26 14:36:38'::timestamp AND c.Score=0;
