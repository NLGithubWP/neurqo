SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2013-06-27 08:39:39'::timestamp AND c.Score=1;
