SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND u.CreationDate>='2013-05-08 12:11:23'::timestamp;
