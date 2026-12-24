SELECT COUNT(*) FROM comments as c, votes as v, users as u WHERE u.Id = c.UserId AND u.Id = v.UserId AND c.CreationDate>='2014-09-03 21:31:53'::timestamp AND u.Reputation>=16 AND u.Reputation<=20;
