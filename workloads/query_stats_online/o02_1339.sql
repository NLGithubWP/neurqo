SELECT COUNT(*) FROM comments as c, badges as b WHERE c.UserId = b.UserId AND b.Date<='2011-03-03 04:23:55'::timestamp AND c.Score=1;
