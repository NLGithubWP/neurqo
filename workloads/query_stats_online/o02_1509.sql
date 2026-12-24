SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-08-14 06:40:25'::timestamp AND c.Score=0;
