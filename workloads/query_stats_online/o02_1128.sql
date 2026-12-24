SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2014-01-30 07:44:58'::timestamp AND c.Score=3;
