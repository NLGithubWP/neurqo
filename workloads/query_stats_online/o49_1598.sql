SELECT COUNT(*) FROM votes as v, posts as p, users as u WHERE v.UserId = u.Id AND p.OwnerUserId = u.Id AND p.CreationDate<='2010-09-16 14:46:00'::timestamp AND u.Views>=194;
