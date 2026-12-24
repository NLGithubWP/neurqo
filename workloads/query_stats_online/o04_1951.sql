SELECT COUNT(*) FROM comments as c, votes as v WHERE c.UserId = v.UserId AND c.Score=1 AND v.CreationDate<='2012-06-03 20:29:43'::timestamp;
